"""Check the local BF16 CUDA stack and exact training preprocessing, without weights."""
import json
from pathlib import Path

import numpy as np
import torch
import triton
import yaml
from flash_attn import flash_attn_func
from torchvision.transforms.v2 import Resize
from transformers import AutoProcessor

from lingbot_pillow_inference.model import CAMERAS, PROJECT, PROMPT, PillowPolicy, data_namespace
from lingbotvla.data.vla_data.utils import FeatureTransform
from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # The fused action expert needs the Triton driver even with --no-compile.
    target = triton.runtime.driver.active.get_current_target()
    assert target.backend == 'cuda'
    q = torch.randn(1, 128, 8, 64, device='cuda', dtype=torch.bfloat16)
    result = flash_attn_func(q, q, q)
    torch.cuda.synchronize()
    assert result.dtype == torch.bfloat16 and torch.isfinite(result).all()
    assets = PROJECT / 'assets'
    cfg = yaml.safe_load((assets / 'training_config.yaml').read_text())
    config = LingbotVLAV2Config(**cfg['model'], **cfg['train'])
    config.tokenizer_path = str(assets / 'Qwen3-VL-4B-Instruct')
    processor = AutoProcessor.from_pretrained(config.tokenizer_path, local_files_only=True)
    policy = object.__new__(PillowPolicy)
    policy.torch = torch
    policy.prompt = PROMPT
    policy.processor = processor
    policy.tokenizer_max_length = config.tokenizer_max_length
    policy.resize = Resize((256, 256), antialias=True)
    policy.transform = FeatureTransform(
        str(assets / 'robot_config.yaml'), data_namespace(cfg['data']), config, processor,
        norm_stats_path=str(assets / 'norm_stats.json'), use_future_image=False,
        use_depth_align=False, image_augment=False)
    with np.load(PROJECT / 'tests/fixtures/preprocess_frame0.npz', allow_pickle=False) as fixture:
        frames = {name: fixture[name] for name in CAMERAS}
        actual = policy.prepare(fixture['raw_state'], frames, 'RGB')
        keys = [key.removeprefix('expected__') for key in fixture.files if key.startswith('expected__')]
        for key in keys:
            assert np.array_equal(actual[key].numpy(), fixture['expected__' + key]), key
        explicit = policy.prepare(fixture['raw_state'], frames, 'RGB', prompt=PROMPT)
        for key in keys:
            assert torch.equal(actual[key], explicit[key]), key
        changed = policy.prepare(fixture['raw_state'], frames, 'RGB',
                                 prompt='Use the right arm to put the block in the tray.')
        assert not torch.equal(actual['lang_tokens'], changed['lang_tokens'])
        assert torch.equal(actual['images'], changed['images'])
        assert torch.equal(actual['state'], changed['state'])
        assert policy.prompt == PROMPT
        bgr = policy.prepare(fixture['raw_state'], {k: v[..., ::-1] for k, v in frames.items()}, 'BGR')
        assert torch.equal(actual['images'], bgr['images'])
    report = dict(ok=True, torch=torch.__version__, cuda=torch.version.cuda,
                  triton=triton.__version__, triton_arch=target.arch,
                  device=torch.cuda.get_device_name(0), bf16_flash_attention=True,
                  model_import=True, exact_training_preprocess_keys=keys, rgb_bgr_parity=True,
                  request_prompt_changes_language_tokens=True,
                  full_checkpoint_inference_tested=False)
    output = PROJECT / 'logs/local_runtime_check.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
