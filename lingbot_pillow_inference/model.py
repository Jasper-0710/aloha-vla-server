"""Training-matched LingBot-VLA 2.0 adapter; no ROS or robot driver imports."""
import hashlib
import json
from pathlib import Path
import re
import time
from types import SimpleNamespace

import numpy as np

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
NATIVE_SHAPE = (480, 640, 3)
ACTION_SPACE = "aloha_recorded_absolute_v1"
IMAGE_PREPROCESSING = "lerobot.float01.torchvision_resize256_antialias.uint8_round.qwen3vl"
PROMPT = "Flip the pillow so that the red-marked side faces up."
PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def observation(state, frames, source_color, *, main_shape=NATIVE_SHAPE):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected 14 finite recorded state values")
    if set(frames) != set(CAMERAS) or source_color not in ("RGB", "BGR"):
        raise ValueError("Expected three native cameras and explicit RGB/BGR")
    images = {}
    for name in CAMERAS:
        frame = np.asarray(frames[name])
        shape = main_shape if name == CAMERAS[0] else NATIVE_SHAPE
        if frame.dtype != np.uint8 or frame.shape != shape:
            raise ValueError(f"{name}: expected uint8 {shape}")
        images[name] = np.ascontiguousarray(frame if source_color == "RGB" else frame[..., ::-1]).copy()
    return {"state": state.copy(), "images": images}


def checkpoint_files(checkpoint):
    directory = Path(checkpoint).expanduser().resolve()
    if (directory / "hf_ckpt").is_dir():
        directory = directory / "hf_ckpt"
    # Flat exports can carry a task and training layout after the numeric step.
    if directory.name == "hf_ckpt":
        match = re.fullmatch(r"global_step_([0-9]+)(?:_[A-Za-z0-9][A-Za-z0-9_.-]*)?", directory.parent.name)
    else:
        match = re.fullmatch(r"hf_ckpt_([0-9]+)(?:_place|_release)?(?:_one_box|_reference_panel|_native)?",
                             directory.name)
    if match is None:
        raise ValueError("Select an explicit global_step_N[/hf_ckpt], "
                         "global_step_N_LABEL[/hf_ckpt] or hf_ckpt_N[_place|_release][_one_box|_reference_panel|_native]; "
                         f"got: {directory}")
    index_path = directory / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shards = []
    for filename in sorted(set(index["weight_map"].values())):
        path = directory / filename
        if path.parent != directory or not path.is_file() or path.stat().st_size < 100:
            raise ValueError(f"Missing/invalid inference shard: {filename}")
        shards.append(path)
    return directory, int(match.group(1)), index, shards


def data_namespace(value):
    data = dict(value)
    for key in ("joints", "norm_type"):
        data[key] = [repr(item) if isinstance(item, dict) else item for item in data[key]]
    return SimpleNamespace(**data)


def bundled_assets(directory):
    # Keep preprocessing tied to the step, even when several HF exports share a parent.
    return (directory.parent if directory.name == "hf_ckpt" else directory) / "inference_assets"


def checkpoint_assets(directory, assets=None):
    """Prefer preprocessing saved beside a copied training checkpoint."""
    if assets is not None:
        return Path(assets).expanduser().resolve()
    bundled = bundled_assets(directory)
    if directory.name == "hf_ckpt" and not bundled.is_dir():
        return PROJECT / "assets"
    return bundled


def unpack_fused_experts(state_dict):
    """Expose stacked expert tensors as upstream eager weights, without rounding."""
    result = {}
    pattern = re.compile(r"^(.*\.mlp\.experts)\.(gate_proj|up_proj|down_proj)$")
    for key, value in state_dict.items():
        match = pattern.fullmatch(key)
        if match is None:
            result[key] = value
            continue
        if value.ndim != 3:
            raise ValueError(f"Expected stacked expert weights: {key}")
        for expert, weights in enumerate(value.unbind(0)):
            result[f"{match[1]}.{expert}.{match[2]}.weight"] = weights
    return result


class PillowPolicy:
    # Only an explicit task adapter can change the internal main-camera canvas.
    main_shape = NATIVE_SHAPE

    def __init__(self, checkpoint, *, assets=None, prompt=PROMPT, num_steps=10,
                 precision="bf16", compile_model=False, memory_fraction=0.9, device="cuda:0"):
        import torch
        import yaml
        from safetensors import safe_open
        from transformers import AutoConfig, AutoProcessor
        from torchvision.transforms.v2 import Resize
        from accelerate import init_empty_weights
        from lingbotvla.data.vla_data.utils import FeatureTransform
        from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
        from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy
        from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import apply_lingbot_qwen3_vl_patch

        if precision not in ("bf16", "fp32") or not 1 <= num_steps <= 100:
            raise ValueError("precision must be bf16/fp32; denoising steps must be 1..100")
        if not prompt.strip() or not 0 < memory_fraction <= 1:
            raise ValueError("Invalid prompt or CUDA memory fraction")
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU and the LingBot environment are required")
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("LingBot inference requires a CUDA device")
        torch.cuda.set_device(self.device)
        torch.cuda.set_per_process_memory_fraction(memory_fraction, self.device)
        self.dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        directory, step, index, shards = checkpoint_files(checkpoint)
        self.assets = checkpoint_assets(directory, assets)
        self.directory = directory
        print(f"Loading step {step} from {directory}; inference assets: {self.assets}", flush=True)
        cfg = yaml.safe_load((self.assets / "training_config.yaml").read_text())
        data = data_namespace(cfg["data"])
        if data.img_size != 256 or cfg["train"]["chunk_size"] != 50:
            raise ValueError("This bridge requires the trained 256px / 50-action pillow configuration")
        config_dict = json.loads((directory / "config.json").read_text())
        tokenizer = self.assets / "Qwen3-VL-4B-Instruct"
        config_dict.update(tokenizer_path=str(tokenizer), use_cache=True, num_steps=num_steps,
                           attention_implementation="eager", freeze_vision_encoder=False,
                           train_expert_only=False)
        if precision == "fp32":
            # Upstream FlashAttention explicitly casts FP32 vision Q/K/V to
            # BF16. Use eager attention to keep this comparison in FP32.
            config_dict["vit_attn_implementation"] = "eager"
            # The fused MoE kernel also unconditionally uses BF16 internally.
            config_dict["moe_implementation"] = "eager"
            config_dict["_moe_implementation"] = "eager"
        config = LingbotVLAV2Config(**config_dict)
        # The upstream constructor resets these fields regardless of **kwargs.
        config.use_cache = True
        config.num_steps = num_steps
        config._moe_implementation = config_dict.get("_moe_implementation", "fused")
        if config.max_action_dim != 55 or config.max_state_dim != 55:
            raise ValueError("Expected the 55-dimensional LingBot-VLA 2.0 architecture")
        self.processor = AutoProcessor.from_pretrained(tokenizer, local_files_only=True)
        self.tokenizer_max_length = config.tokenizer_max_length
        encoded = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=False)
        if len(encoded) > config.tokenizer_max_length:
            raise ValueError("Prompt would be truncated")
        apply_lingbot_qwen3_vl_patch()
        digest = hashlib.sha256()
        state_dict = {}
        for path in [directory / "config.json", directory / "model.safetensors.index.json", *shards]:
            before = path.stat()
            file_sha = sha256(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("Checkpoint is still being written; select a completed checkpoint")
            digest.update(path.name.encode() + b"\0" + file_sha.encode())
            if path in shards:
                with safe_open(path, framework="pt", device="cpu") as stream:
                    for key in stream.keys():
                        if key in state_dict:
                            raise ValueError(f"Duplicate tensor {key}")
                        state_dict[key] = stream.get_tensor(key)
        if set(state_dict) != set(index["weight_map"]):
            raise ValueError("Checkpoint tensors do not match the index")
        checkpoint_dtypes = sorted({str(value.dtype) for value in state_dict.values()
                                    if value.is_floating_point()})
        if precision == "fp32" and checkpoint_dtypes != ["torch.float32"]:
            raise ValueError("FP32 inference requires original FP32 training weights; "
                             "casting a BF16 export to FP32 cannot restore lost precision")
        if precision == "fp32":
            state_dict = unpack_fused_experts(state_dict)
        # Load on CPU, then cast before moving to CUDA. No full FP32 GPU copy.
        # Avoid allocating a second, randomly-initialized 6B CPU model. Keep
        # nonpersistent rotary buffers real while parameters are materialized
        # by the strict assign=True checkpoint load below.
        with init_empty_weights(include_buffers=False):
            model = LingbotVlaV2Policy(config, eval=True)
        model.load_state_dict(state_dict, strict=True, assign=True)
        if any(value.is_meta for value in [*model.parameters(), *model.buffers()]):
            raise RuntimeError("Checkpoint loading left unmaterialized model tensors")
        del state_dict
        self.model = model.to(dtype=self.dtype).to(self.device).eval().requires_grad_(False)
        if precision == "fp32":
            # The upstream policy constructor sets 'high', permitting TF32.
            # Override it after construction for full-precision comparisons.
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
        self.model.model._use_compile_predict_velocity = bool(compile_model)
        self.model.model._compiled_predict_velocity = None
        self.resize = Resize((256, 256), antialias=True)
        self.transform = FeatureTransform(str(self.assets / "robot_config.yaml"), data, config,
                                          self.processor, chunk_size=50,
                                          norm_stats_path=str(self.assets / "norm_stats.json"),
                                          image_augment=False, use_depth_align=False,
                                          use_future_image=False)
        action_mapping = self.transform.action_subtract_state
        if (set(action_mapping) != {"action.arm.position", "action.effector.position"}
                or type(action_mapping["action.arm.position"]) is not bool
                or action_mapping["action.effector.position"] is not False):
            raise ValueError("Expected absolute or delta arm joints and absolute recorded grippers")
        delta_joint_training = action_mapping["action.arm.position"]
        self.prompt = prompt
        code = Path(__import__("lingbotvla").__file__).resolve().parent
        implementation = {str(p.relative_to(code)): sha256(p) for p in [
            code / "models/vla/lingbot_vla/modeling_lingbot_vla_v2.py",
            code / "data/vla_data/utils.py", code / "data/vla_data/transform.py"]}
        assets_sha = {str(p.relative_to(self.assets)): sha256(p)
                      for p in sorted(self.assets.rglob("*")) if p.is_file()}
        checkpoint_sha = digest.hexdigest()
        policy_sha = hashlib.sha256(json.dumps({"checkpoint": checkpoint_sha, "assets": assets_sha,
            "prompt": prompt, "num_steps": num_steps, "precision": precision,
            "compile": compile_model, "implementation": implementation,
            "adapter": sha256(Path(__file__))}, sort_keys=True).encode()).hexdigest()
        self.identity = dict(model_family="lingbot_v2", protocol="aloha_lingbot_v2_tcp.v1",
            checkpoint_sha256=checkpoint_sha, policy_sha256=policy_sha, step=step,
            model_dir=str(directory), camera_names=list(CAMERAS), native_shape=list(NATIVE_SHAPE),
            model_image_shape=[256, 256, 3], image_preprocessing=IMAGE_PREPROCESSING,
            action_shape=[50, 14], action_space=ACTION_SPACE, fps=50, precision=precision,
            normalization="training_meanstd", adapt_to_pi=False, delta_joint_training=delta_joint_training,
            absolute_joint_output=True, rtc=False, base_action=False,
            source_live_deployment_ready=False, prompt=prompt, denoising_steps=num_steps,
            checkpoint_dtypes=checkpoint_dtypes,
            vision_attention=config.vit_attn_implementation,
            moe_implementation=config._moe_implementation,
            float32_matmul_precision=torch.get_float32_matmul_precision(),
            implementation_sha256=implementation, norm_sha256=assets_sha["norm_stats.json"],
            cpu_threads=torch.get_num_threads())

    def validate_prompt(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty language instruction is required")
        encoded = self.processor.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=False)
        if len(encoded) > self.tokenizer_max_length:
            raise ValueError("Prompt would be truncated by the training tokenizer")

    def prepare(self, state, frames, source_color, *, prompt=None):
        if prompt is not None:
            self.validate_prompt(prompt)
        value = observation(state, frames, source_color, main_shape=self.main_shape)
        raw = {"observation.state": self.torch.from_numpy(value["state"]),
               "task": self.prompt if prompt is None else prompt}
        for name, frame in value["images"].items():
            tensor = self.torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            raw["observation.images." + name] = self.resize(tensor)
        return self.transform.apply(raw, policy_eval=True)

    def infer(self, state, frames, source_color, *, seed=None, prompt=None):
        torch = self.torch
        started = time.perf_counter()
        sample = self.prepare(state, frames, source_color, prompt=prompt)
        prepared_at = time.perf_counter()
        noise = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn((1, 50, 55), device=self.device, dtype=self.dtype, generator=generator)
        with torch.inference_mode():
            normalized = self.model.sample_actions(
                sample["images"].unsqueeze(0).to(self.device, self.dtype),
                sample["img_masks"].unsqueeze(0).to(self.device),
                sample["lang_tokens"].unsqueeze(0).to(self.device),
                sample["lang_masks"].unsqueeze(0).to(self.device),
                sample["state"].unsqueeze(0).to(self.device, self.dtype),
                noise=noise, image_grid_thw=sample["image_grid_thw"].unsqueeze(0).to(self.device))
            sample["actions"] = normalized[0].float().cpu()
        sampled_at = time.perf_counter()
        # Keep the original normalized FP32 state for delta->absolute inversion.
        result = self.transform.unapply(sample)["action"].numpy().astype(np.float32)
        if result.shape != (50, 14) or not np.isfinite(result).all():
            raise RuntimeError("Invalid absolute action output")
        return {"actions": result, "inference_ms": (time.perf_counter() - started) * 1000,
                "preprocess_ms": (prepared_at - started) * 1000,
                "sampling_ms": (sampled_at - prepared_at) * 1000}

    def smoke(self, count=3, *, seed=42):
        state = np.zeros(14, dtype=np.float32)
        stats = self.transform.normalizer.norm_stats
        state[[0,1,2,3,4,5,7,8,9,10,11,12]] = stats["observation.state.arm.position"]["mean"]
        state[[6,13]] = stats["observation.state.effector.position"]["mean"]
        frames = {name: np.zeros(self.main_shape if name == CAMERAS[0] else NATIVE_SHAPE,
                                 dtype=np.uint8) for name in CAMERAS}
        timings = [self.infer(state, frames, "RGB", seed=seed)["inference_ms"] for _ in range(count)]
        return dict(self.identity, timings_ms=timings, warm_median_ms=float(np.median(timings[1:])),
                    peak_allocated_gib=self.torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=self.torch.cuda.max_memory_reserved() / 2**30,
                    synthetic_smoke_only=True)
