"""Resolve pickup/place training assets and reuse LingBot's trained transforms and sampler."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from aloha_vla_server.contracts import CAMERAS, Observation, validate_actions, validate_prompt
from aloha_vla_server.http_server import RequestError
from lingbot_pillow_inference.http_adapter import Policy
from lingbot_pillow_inference.model import PROJECT, PillowPolicy, bundled_assets, checkpoint_files, sha256
from . import scene

TOKENIZER = 'Qwen3-VL-4B-Instruct'
PROFILE = 'aloha_pickup_rgb3'
PROFILES = {'pickup': PROFILE, 'place': 'aloha_release_rgb3'}
DEFAULT_ACTION_LOWPASS_ALPHA = 0.5
ARM_SEEDS = ('first', 'guarded-median5')


def lowpass_alpha(value):
    alpha = float(value)
    if not 0 < alpha <= 1:
        raise ValueError('Action low-pass alpha must be in (0, 1]')
    return alpha


def _lowpass_arm_targets(actions, alpha, *, guarded_state=None):
    """Smooth one validated chunk independently, optionally guarding its initial arm pose."""
    if alpha == 1.0:
        return actions
    filtered = actions.astype(np.float64, order='C')
    # Each arm occupies seven columns: six joint targets followed by its gripper.
    joints = filtered.reshape(len(filtered), 2, 7)[:, :, :6]
    if guarded_state is not None:
        observed = np.asarray(guarded_state, dtype=np.float64).reshape(2, 7)[:, :6]
        first, second = joints[:2]
        median = np.median(joints[:5], axis=0)
        # Never advance a joint beyond its first target or across the observed pose.
        between = (np.minimum(observed, first) <= median) & (median <= np.maximum(observed, first))
        smaller_step = np.abs(second - median) <= np.abs(second - first)
        np.copyto(first, median, where=between & smaller_step)
    for t in range(1, len(joints)):
        joints[t] = alpha * joints[t] + (1.0 - alpha) * joints[t - 1]
    return filtered.astype(actions.dtype)


def _median3_grippers(actions):
    """Remove isolated gripper peaks without moving either endpoint or a monotone ramp."""
    filtered = actions.copy()
    grippers = actions[:, 6::7]
    filtered[1:-1, 6::7] = np.median([grippers[:-2], grippers[1:-1], grippers[2:]], axis=0)
    return filtered


def check_training(training, robot, stats, profile):
    data = training['data']
    if (data['data_name'] != profile or data.get('img_size', 256) != 256
            or training['train']['chunk_size'] != 50 or stats.get('horizon', 50) != 50):
        raise ValueError(f'Expected {profile} with 256px inputs and a 50-frame horizon, got {data["data_name"]}')
    images = {key: spec['origin_keys'] for item in robot['images'] for key, spec in item.items()}
    names = ['camera_top', 'camera_wrist_left', 'camera_wrist_right']
    if data['cameras'] != names or images != {'observation.images.' + name: 'observation.images.' + cam
                                             for name, cam in zip(names, CAMERAS)}:
        raise ValueError(f'Unexpected {profile} camera mapping')
    for group, key in [('states', 'observation.state'), ('actions', 'action')]:
        fields = {name: spec for entry in robot[group] for name, spec in entry.items()}
        for kind, slices, size in [('arm', [(0, 6), (7, 13)], 12), ('effector', [(6, 7), (13, 14)], 2)]:
            field = f'{key}.{kind}.position'
            spec = fields[field]
            if spec['origin_keys'] != [{key: {'start': lo, 'end': hi}} for lo, hi in slices]:
                raise ValueError(f'Unexpected axes for {field}')
            if group == 'actions' and spec['subtract_state'] is not False:
                raise ValueError(f'{profile} requires absolute joints and grippers (subtract_state: false)')
            for name in ('mean', 'std'):
                value = np.asarray(stats['norm_stats'][field][name], dtype=np.float32)
                if value.shape != (size,) or not np.isfinite(value).all() or (name == 'std' and (value < 0).any()):
                    raise ValueError(f'Invalid {field} {name}')


@contextmanager
def guided_assets(checkpoint, assets=None, tokenizer=None, *, mode, hint_layout=scene.HintLayout.REFERENCE_PANEL,
                  release_point_mode=None):
    """Accept the deployment layout or the unmodified output of export script 7."""
    import yaml

    hint_layout = scene.HintLayout(hint_layout)
    profile = PROFILES[mode]
    if assets is None:
        directory, _, _, _ = checkpoint_files(checkpoint)
        root = bundled_assets(directory)
    else:
        root = Path(assets).expanduser().resolve()
    exported = (root / 'configs/train.yaml').is_file()
    if exported:
        config = root / 'configs/train.yaml'
        robot = root / f'configs/robot_configs/{profile}.yaml'
        stats = root / f'assets/norm_stats/{profile}.json'
    else:
        config, robot, stats = (root / f for f in ('training_config.yaml', 'robot_config.yaml', 'norm_stats.json'))
    for path in (config, robot, stats):
        if not path.is_file():
            raise ValueError(f'Missing {path}. Pass --assets with the {profile} export or its inference_assets.')
    training = yaml.safe_load(config.read_text())
    check_training(training, yaml.safe_load(robot.read_text()), json.loads(stats.read_text()), profile)
    default_prompt = scene.DEFAULT_PROMPTS[mode]
    manifest = root / 'export_manifest.json'
    if manifest.is_file():
        settings = json.loads(manifest.read_text())['settings']
        if settings['hint_layout'] != hint_layout.value:
            raise ValueError(f"{manifest} specifies hint_layout={settings['hint_layout']!r}, "
                             f"but the server requested --hint-layout {hint_layout.value}")
        if (settings['profile'] != profile or settings['horizon'] != 50
                or not isinstance(settings['tasks'], list) or len(settings['tasks']) != 1):
            raise ValueError(f'Expected a {profile} export with one task and horizon=50')
        validate_prompt(settings['tasks'][0], True)
        if mode == 'pickup':
            if (settings.get('pickup_box_mode', 'first_n_frames') not in ('first_frame', 'first_n_frames')
                    or settings['box_frames'] != 1):
                raise ValueError('Expected a first-frame pickup box (box_frames=1)')
            default_prompt = settings['tasks'][0]
        else:
            trained_mode = settings.get('release_point_mode', 'persistent')
            if trained_mode not in scene.POINT_MODES or release_point_mode not in (None, trained_mode):
                raise ValueError(f'{manifest} specifies release_point_mode={trained_mode!r}. '
                                 'Check the export or --release-point-mode.')
            release_point_mode = trained_mode
    if mode == 'place' and release_point_mode is None:
        release_point_mode = 'persistent'
    source = Path(tokenizer).expanduser() if tokenizer else root / TOKENIZER
    if not tokenizer and not source.exists():
        source = PROJECT / 'assets' / TOKENIZER
    if not (source / 'tokenizer.json').is_file():
        raise ValueError(f'Missing Qwen3-VL tokenizer in {source}')
    print(f'{mode.title()} training assets: {root}, tokenizer: {source}', flush=True)
    if not exported and source == root / TOKENIZER and 'img_size' in training['data']:
        yield root, default_prompt, release_point_mode
        return
    # The training YAML can omit the upstream 256px default. Materialize only
    # the small deployment assets, never copy the dataset or modify its files.
    with tempfile.TemporaryDirectory(prefix=f'linbot-{mode}-') as tmp:
        out = Path(tmp)
        training['data'].setdefault('img_size', 256)
        (out / 'training_config.yaml').write_text(yaml.safe_dump(training, sort_keys=False))
        shutil.copyfile(robot, out / 'robot_config.yaml')
        shutil.copyfile(stats, out / 'norm_stats.json')
        tokenizer_dir = out / TOKENIZER
        tokenizer_dir.mkdir()
        for file in source.iterdir():
            if file.is_file() and file.suffix in ('.json', '.txt', '.jinja', '.model'):
                shutil.copyfile(file, tokenizer_dir / file.name)
        yield out, default_prompt, release_point_mode


@contextmanager
def pickup_assets(checkpoint, assets=None, tokenizer=None, *, hint_layout=scene.HintLayout.REFERENCE_PANEL):
    """Keep the two-value pickup API for existing callers."""
    with guided_assets(checkpoint, assets, tokenizer, mode='pickup', hint_layout=hint_layout) as (root, prompt, _):
        yield root, prompt


class GuidedCore(PillowPolicy):
    """Use the layout's head dimensions for preprocessing and GPU warmup alike."""

    def __init__(self, checkpoint, *, hint_layout=scene.HintLayout.REFERENCE_PANEL, **kwargs):
        self.main_shape = scene.HintLayout(hint_layout).main_shape
        super().__init__(checkpoint, **kwargs)


class GuidedPolicy(Policy):
    def __init__(self, core, target_scene, *, action_lowpass_alpha=DEFAULT_ACTION_LOWPASS_ALPHA,
                 arm_seed='first', gripper_median3=False):
        super().__init__(core)
        if core.identity['delta_joint_training'] is not False:
            raise ValueError(f'{target_scene.mode} requires the absolute-action training assets')
        self.scene = target_scene
        self.action_lowpass_alpha = lowpass_alpha(action_lowpass_alpha)
        if arm_seed not in ARM_SEEDS or (arm_seed != 'first' and self.action_lowpass_alpha == 1.0):
            raise ValueError('Use arm_seed=first, or guarded-median5 with low-pass alpha < 1')
        self.arm_seed = arm_seed
        self.gripper_median3 = gripper_median3
        identity = (self.info.model_id + sha256(__file__) + sha256(scene.__file__)
                    + json.dumps({**target_scene.settings, **self.filter_settings}, sort_keys=True))
        digest = hashlib.sha256(identity.encode()).hexdigest()
        self.info = replace(self.info, model_id=f'linbot-{target_scene.mode}:step-{self.info.step}:{digest}',
                            prompt_required=False)

    @property
    def filter_settings(self):
        return dict(action_lowpass_alpha=self.action_lowpass_alpha, arm_seed=self.arm_seed,
                    gripper_median3=self.gripper_median3)

    def infer(self, state, images, prompt, *, revision=None, frame_index=None, trace=None):
        state = Observation(state, images).validate()
        validate_prompt(prompt, False)
        if revision is None:
            revision = self.scene.status()['revision']
        self.scene.update(images['cam_high'])
        try:
            head, default_prompt = self.scene.panel(revision, images['cam_high'], frame_index,
                                                    for_model=True, trace=trace)
        except RequestError:
            raise
        except ValueError as exc:
            raise RequestError(400, str(exc)) from exc
        task = prompt if prompt.strip() else default_prompt
        result = self.policy.infer(state, dict(images, cam_high=head), 'RGB', prompt=task)
        raw = np.asarray(result['actions'], dtype=np.float32)
        validate_actions(raw.tolist(), self.info.action_shape)
        actions = _lowpass_arm_targets(raw, self.action_lowpass_alpha,
                                       guarded_state=state if self.arm_seed == 'guarded-median5' else None)
        if self.gripper_median3:
            actions = _median3_grippers(actions)
        # Discard a prediction for a replaced target. Visibility changes apply to new inputs.
        chunk = self.scene.completed(revision, raw, actions)
        if trace is not None:
            trace.update(chunk=chunk, raw=raw.copy(), core_ms=result.get('inference_ms'),
                         preprocess_ms=result.get('preprocess_ms'), sampling_ms=result.get('sampling_ms'))
        return actions


PickupCore = GuidedCore
PickupPolicy = GuidedPolicy
