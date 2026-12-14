"""LingBot factory for the shared aloha-vla-server HTTP launcher.

No robot, ROS, capture or action-execution code is imported here.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from aloha_vla_server.contracts import (
    ACTION_SPACE, Observation, service_info, validate_actions, validate_prompt,
)

from .model import PROMPT, sha256


class Policy:
    def __init__(self, policy):
        self.policy = policy
        identity = policy.identity
        if (identity['action_space'] != ACTION_SPACE or identity['action_shape'] != [50, 14]
                or identity['fps'] != 50 or not identity['absolute_joint_output']):
            raise ValueError('Expected absolute ALOHA 50x14 targets at 50 Hz')
        # The underlying identity already covers full weights, assets, inference
        # settings and the training implementation. Include this bridge too.
        digest = hashlib.sha256((identity['policy_sha256'] + sha256(Path(__file__))).encode()).hexdigest()
        self.info = service_info(f"lingbot-vla-v2:step-{identity['step']}:{digest}",
                                 [50, 14], 50.0, True, identity['step'])

    def infer(self, state, images, prompt):
        state = Observation(state, images).validate()
        validate_prompt(prompt, required=True)
        result = self.policy.infer(state, images, 'RGB', prompt=prompt)
        # FeatureTransform.unapply already restores absolute arm targets and
        # the original master-gripper labels. Do not apply gripper scaling twice.
        actions = np.asarray(result['actions'], dtype=np.float32)
        validate_actions(actions.tolist(), self.info.action_shape)
        return actions

    def warmup(self):
        print('Warming up LingBot BF16/FP32 predictions; initial compilation may take several minutes.',
              flush=True)
        # HTTP has no seed field. Match production's noise allocation path;
        # warming only a seeded path can cause another compile on the first RPC.
        print(json.dumps(self.policy.smoke(3, seed=None), indent=2), flush=True)


def load_policy(*, checkpoint: Path, device: str):
    """The exact factory signature required by aloha-vla-server."""
    import torch
    from .model import PillowPolicy

    threads = int(os.environ.get('LINGBOT_CPU_THREADS', '4'))
    if threads < 1:
        raise ValueError('LINGBOT_CPU_THREADS must be positive')
    compile_value = os.environ.get('LINGBOT_COMPILE', '1')
    if compile_value not in ('0', '1'):
        raise ValueError('LINGBOT_COMPILE must be 0 or 1')
    torch.set_num_threads(threads)
    policy = PillowPolicy(
        checkpoint, device=device, assets=os.environ.get('LINGBOT_ASSETS') or None,
        precision=os.environ.get('LINGBOT_PRECISION', 'bf16'),
        num_steps=int(os.environ.get('LINGBOT_NUM_STEPS', '10')),
        compile_model=compile_value == '1',
        memory_fraction=float(os.environ.get('LINGBOT_MEMORY_FRACTION', '0.9')),
        prompt=os.environ.get('LINGBOT_WARMUP_PROMPT', PROMPT))
    return Policy(policy)
