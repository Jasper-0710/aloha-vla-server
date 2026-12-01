"""DreamZero-only adapter. Never imports ACT, Flash ALOHA, or an ACT checkpoint.

Uses the DreamZero checkout's verified AgiBot -> LoRA -> official unapply path.
Only an explicit DreamZero entry imports this module. No GPU work on import.
"""
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np

from .contracts import CAMERAS, Observation, service_info, validate_prompt


def dreamzero_hooks(root):
    expected = ('ws/src/inference/serve_pillow.py', 'ws/src/evaluation/pillow_eval_policy.py',
                'groot/vla/model/dreamzero/base_vla.py')
    for relative in expected:
        if not (root / relative).is_file():
            raise ValueError(f'--dreamzero-root is missing {relative}: {root}')
    # Refuse a different preimported 'ws' rather than silently loading the wrong repo.
    existing = sys.modules.get('ws.src.inference.serve_pillow')
    if existing is not None and Path(existing.__file__).resolve() != root/'ws/src/inference/serve_pillow.py':
        raise ValueError('A different DreamZero checkout is already imported; start a fresh process')
    sys.path.insert(0, str(root))
    common = import_module('ws.src.common.pillow')
    shadow = import_module('ws.src.inference.serve_pillow')
    evaluation = import_module('ws.src.evaluation.pillow_eval_policy')
    for module in (common, shadow, evaluation):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ValueError(f'Imported another checkout: {module.__file__}')
    return SimpleNamespace(task=common.TASK, wan_files=common.WAN_FILES,
                           train_layout=shadow.train_layout, infer=shadow.infer,
                           select_gpu=shadow.select_gpu, recipe=evaluation.recipe,
                           single_gpu_mask=evaluation.single_gpu_mask,
                           independent_policy=evaluation.independent_policy)


def model_identity(ckpt, verified, weight_mode, seed, wan_files):
    """Read-only startup fingerprint of tuned weights/config and frozen-file identity.

    Frozen multi-GB files use path/size/mtime, not full content hashes. This is a
    deployment handshake identity, not a cryptographic checksum of the entire base.
    """
    digest = hashlib.sha256()
    for path in [*verified.tuned_files, ckpt/'config.json', ckpt/'experiment_cfg/metadata.json']:
        digest.update(path.name.encode('utf-8'))
        with path.open('rb') as src:
            for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
                digest.update(block)
    components = [*verified.base_files, *(verified.wan / name for name in wan_files)]
    source = [(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in components]
    digest.update(json.dumps(dict(config=verified.config, sources=source,
                                  tokenizer=str(verified.tokenizer), seed=seed,
                                  weight_mode=weight_mode), sort_keys=True).encode('utf-8'))
    slug = re.sub(r'[^A-Za-z0-9_.-]+', '-', ckpt.parent.name)[:48] or 'pillow'
    step = int(ckpt.name.removeprefix('checkpoint-'))
    return f'dreamzero-{slug}-step{step}-{weight_mode}-{digest.hexdigest()[:16]}'


class DreamZeroCheckpointPolicy:
    """Single GPU, independent-window pillow predictions, native [24,14] at 50Hz.

    Construction is CPU preflight only. Enter as a context manager to load the
    model once; exiting closes the owned distributed context. Never writes weights.
    """
    def __init__(self, checkpoint, train_data, dreamzero_root, *, gpu=1,
                 base=None, wan=None, tokenizer=None, weight_mode='bf16', seed=1140):
        self.root = Path(dreamzero_root).expanduser().resolve(strict=True)
        self.checkpoint = self.resolve(checkpoint)
        self.train_data = self.resolve(train_data)
        if not re.fullmatch(r'checkpoint-\d+', self.checkpoint.name):
            raise ValueError('--checkpoint must be a DreamZero checkpoint-N directory, not ACT .ckpt')
        if type(gpu) is not int or gpu not in range(1, 7):
            raise ValueError('Choose one assigned physical GPU in 1..6')
        if weight_mode not in ('bf16', 'int8-weight-only'):
            raise ValueError('Expected bf16 or int8-weight-only')
        if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
            raise ValueError('seed must be 0..2^32-1')
        self.gpu, self.weight_mode, self.seed = gpu, weight_mode, seed
        self.hooks = dreamzero_hooks(self.root)
        self.task = self.hooks.task
        self.layout = self.hooks.train_layout(self.train_data)
        overrides = {}
        if wan is not None:
            overrides['wan_override'] = self.resolve(wan)
        if tokenizer is not None:
            overrides['tokenizer_override'] = self.resolve(tokenizer)
        self.verified = self.hooks.recipe(self.checkpoint, self.train_data, self.layout,
                                         self.resolve(base) if base is not None else None, **overrides)
        self._context = self._predict = self._torch = None
        self._info = None

    def resolve(self, path):
        path = Path(path).expanduser()
        # Relative model/data paths are ALWAYS relative to --dreamzero-root, not ACT root.
        return (path if path.is_absolute() else self.root/path).resolve(strict=True)

    @property
    def info(self):
        if self._info is None:
            identity = model_identity(self.checkpoint, self.verified, self.weight_mode,
                                      self.seed, self.hooks.wan_files)
            self._info = service_info(identity, [24, 14], 50.0, False,
                                      int(self.checkpoint.name.removeprefix('checkpoint-')))
        return self._info

    def info_dict(self):
        return dict(self.info.as_dict(), model_family='dreamzero',
                    checkpoint=self.checkpoint.name, checkpoint_run=self.checkpoint.parent.name,
                    weight_mode=self.weight_mode, seed=self.seed, default_prompt=self.task,
                    supported_prompts=[self.task], inference_mode='independent-window',
                    execution_supported=False)

    def __enter__(self):
        if self._context is not None:
            raise RuntimeError('DreamZero policy is already open')
        self.hooks.select_gpu(self.gpu)  # Before torch import; cuda:0 maps to this physical GPU.
        self.hooks.single_gpu_mask()
        import torch
        context = self.hooks.independent_policy(self.checkpoint, self.verified, self.seed,
                                                int8_weights=self.weight_mode == 'int8-weight-only')
        _, self._predict = context.__enter__()
        self._context, self._torch = context, torch
        return self

    def __exit__(self, *exc):
        context, self._context = self._context, None
        self._predict = self._torch = None
        if context is not None:
            return context.__exit__(*exc)

    def infer(self, state, images, prompt=''):
        validate_prompt(prompt, False)
        if prompt.strip() not in ('', self.task):
            raise ValueError(f'This checkpoint only supports: {self.task}')
        q = Observation(state, images).validate()
        if self._predict is None:
            raise RuntimeError('Enter the DreamZero policy context before inference')
        self._torch.cuda.synchronize()
        actions = self.hooks.infer(q, [images[name] for name in CAMERAS], self.layout, self._predict)
        self._torch.cuda.synchronize()
        # Official unapply already restored absolute actions. Do NOT add state here.
        actions = np.asarray(actions)
        if actions.shape != (24, 14) or not np.isfinite(actions).all():
            raise ValueError('DreamZero returned invalid actions; expected [24,14]')
        return actions
