"""Load a Flash ALOHA ACT training checkpoint for read-only prediction."""

from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import pickle
import sys

import numpy as np

from .act_prepared_images import SHAPE as PREPARED_SHAPE, transport_contract
from .contracts import ACTION_SPACE, CAMERAS, DOF, IMAGE_SHAPE, STATE_SPACE, Observation, service_info

CHECKPOINT_FORMAT = 'wp_ws.act_baseline.v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_field(parent, key):
    value = parent.get(key)
    require(isinstance(value, dict), f'Checkpoint is missing a valid {key} object')
    return value


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def load_checkpoint(torch, path):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        digest = sha256(stream)
        stream.seek(0)
        try:
            payload = torch.load(stream, map_location='cpu', weights_only=True)
        except (EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(f'Could not load {path} as a weights-only ACT checkpoint: {exc}') from exc
        after = os.fstat(stream.fileno())
        require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                f'Checkpoint changed while loading: {path}')
    require(isinstance(payload, dict) and payload.get('format') == CHECKPOINT_FORMAT,
            f'Expected Flash ALOHA checkpoint format {CHECKPOINT_FORMAT}: {path}')
    return payload, digest


class ActCheckpointPolicy:
    def __init__(self, checkpoint, flash_root, device):
        self.checkpoint = Path(checkpoint).expanduser().absolute()
        source = Path(flash_root).expanduser().resolve() / 'src'
        act_path = source / 'policy/act.py'
        image_path = source / 'contracts/standard_image_processing.py'
        require(act_path.is_file() and image_path.is_file(), f'Missing Flash ALOHA runtime: {source}')
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        import torch
        from contracts import standard_image_processing
        from policy import act

        payload, digest = load_checkpoint(torch, self.checkpoint)
        # The training bundle includes its own configuration and statistics.
        # Reading these from the selected file keeps them paired with its weights.
        config = object_field(payload, 'run_config')
        stats = object_field(payload, 'normalization_stats')
        policy = object_field(payload, 'policy_config')
        require(config.get('format') == CHECKPOINT_FORMAT and config.get('policy_config') == policy,
                'Checkpoint policy configuration differs from its run_config')
        require(policy.get('policy_class') == 'ACT' and policy.get('precision') == 'bf16'
                and policy.get('training_time_rtc') is False,
                'Expected a native BF16 ACT policy without training-time RTC')
        require(policy.get('state_dim') == DOF and policy.get('action_dim') == DOF
                and policy.get('state_idx') is None and policy.get('action_idx') is None,
                f'Expected matching {DOF}D ALOHA state and action axes')
        require(policy.get('camera_names') == list(CAMERAS)
                and policy.get('base_camera_names', list(CAMERAS)) == list(CAMERAS),
                'Checkpoint camera order differs from the ALOHA observation contract')
        data = object_field(config, 'data_config')
        require(data.get('use_base_action') is False and data.get('state_key') == 'observation.state'
                and data.get('action_key') == 'action', 'Unsupported ALOHA state/action labels or base action')
        require(stats.get('scope') == 'train_episode_indices_only' and stats.get('gripper_labels') == 'preserve_raw',
                'Expected training-only normalization statistics with the original gripper labels')

        self.images = standard_image_processing
        image = object_field(config, 'image_preprocessing')
        image_config = object_field(image, 'configuration')
        expected_cameras = ['observation.images.' + name for name in CAMERAS]
        require(image_config.get('policy_config') == policy and image.get('profile') == 'Standard ACT/Flow',
                'Expected the shared image profile with the saved ACT configuration')
        require(image.get('source_color') == 'RGB' and image.get('camera_keys_in_order') == expected_cameras
                and image.get('native_shapes') == {name: list(IMAGE_SHAPE) for name in expected_cameras},
                'Checkpoint training camera inputs differ from the ALOHA observation contract')
        require(image.get('crop') is None and image.get('letterbox') is False and image.get('augmentation') is None
                and self.images.masking_strategy(image_config) is None,
                'Checkpoint declares extra image transforms outside the supported profile')
        self.spec = self.images.policy_image_spec(image_config)
        require(asdict(self.spec) == image.get('spec'), 'Image specification differs from the training manifest')
        implementation = object_field(config, 'implementation_sha256')
        for name, path, module in [('native_act', act_path, act), ('shared_images', image_path, self.images)]:
            require(Path(module.__file__).resolve() == path.resolve(), f'Imported an unexpected runtime: {module.__file__}')
            with path.open('rb') as stream:
                require(sha256(stream) == implementation.get(name),
                        f'Training implementation differs for {path}. Select the matching checkout with --flash-root.')

        self.state_mean, self.state_std = self._normalization(stats, 'state')
        self.action_mean, self.action_std = self._normalization(stats, 'action')
        step = payload.get('step')
        require(type(step) is int and step >= 0, 'Checkpoint must contain a nonnegative training step')
        fps = object_field(config, 'provenance').get('declared_fps')
        self.info = service_info(f'act:{digest}', [policy.get('num_queries'), DOF], fps, False, step)
        self.identity = dict(model_id=self.info.model_id, checkpoint_sha256=digest, step=step,
                             camera_names=list(CAMERAS), native_shape=list(IMAGE_SHAPE),
                             state_space=STATE_SPACE, action_space=ACTION_SPACE, absolute_joint_output=True,
                             action_shape=list(self.info.action_shape), fps=self.info.fps, base_action=False)
        prepared = transport_contract(self.images, self.spec, implementation['shared_images'])
        if prepared is not None:
            self.identity['prepared_image_transport'] = prepared

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            require(torch.cuda.is_available(), 'CUDA is unavailable')
            with torch.cuda.device(self.device):
                require(torch.cuda.is_bf16_supported(), f'CUDA BF16 is unavailable on {self.device}')
        self.policy = act.ACTPolicy(policy)
        self.policy.deserialize(object_field(payload, 'model_state_dict'))  # Native strict loading.
        self.policy.eval().to(self.device)

    @staticmethod
    def _normalization(stats, group):
        values = object_field(stats, group)
        mean = np.asarray(values.get('mean'), dtype=np.float32)
        std = np.asarray(values.get('std'), dtype=np.float32)
        require(mean.shape == std.shape == (DOF,) and np.isfinite(mean).all()
                and np.isfinite(std).all() and (std > 0).all(), f'Invalid {group} normalization statistics')
        return mean, std

    def infer(self, state, frames, _prompt='', *, source_color='RGB', prepared=False):
        if prepared:
            require(source_color == 'RGB' and 'prepared_image_transport' in self.identity,
                    'Checkpoint does not support these prepared frames')
        state = Observation(state, frames).validate(image_shape=PREPARED_SHAPE if prepared else IMAGE_SHAPE)
        state = (state - self.state_mean) / self.state_std
        require(np.isfinite(state).all(), 'Non-finite normalized state')
        pixels = np.stack([self.images.image_to_chw(frames[name], self.spec, source_color=source_color)
                           for name in CAMERAS])
        torch = self.torch
        with torch.inference_mode():
            normalized = self.policy(torch.from_numpy(state).unsqueeze(0).to(self.device),
                                     torch.from_numpy(pixels).unsqueeze(0).to(self.device)).float().cpu().numpy()[0]
        require(normalized.shape == self.info.action_shape and np.isfinite(normalized).all(), 'Invalid ACT output')
        actions = normalized * self.action_std + self.action_mean
        require(np.isfinite(actions).all(), 'Non-finite denormalized ACT output')
        return actions

    def warmup(self):
        frames = {name: np.zeros(IMAGE_SHAPE, dtype=np.uint8) for name in CAMERAS}
        self.infer(self.state_mean, frames)
