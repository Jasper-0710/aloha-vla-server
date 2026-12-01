"""Server-side validation for the aloha.vla.v1 and legacy ACT contracts."""

import base64
from dataclasses import dataclass
import math
from typing import Optional
import zlib

import numpy as np

SCHEMA = 'aloha.vla.v1'
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
IMAGE_SHAPE = (480, 640, 3)
IMAGE_BYTES = math.prod(IMAGE_SHAPE)
IMAGE_ENCODING = 'rgb8-zlib-base64'
STATE_SPACE = 'aloha_recorded_qpos_v1'
ACTION_SPACE = 'aloha_recorded_absolute_v1'
DOF = 14
MAX_ACTION_STEPS = 512
MAX_PROMPT_BYTES = 4096
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_RESPONSE_BYTES = 512 * 1024


class ProtocolError(RuntimeError):
    """An inference service returned an incompatible or invalid response."""


@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    images: dict

    def validate(self, *, image_shape=IMAGE_SHAPE):
        state = np.asarray(self.state, dtype=np.float32)
        if state.shape != (DOF,) or not np.isfinite(state).all():
            raise ValueError(f'Expected {DOF} finite state values')
        if set(self.images) != set(CAMERAS):
            raise ValueError(f'Expected camera keys {CAMERAS}')
        for name in CAMERAS:
            frame = self.images[name]
            if not isinstance(frame, np.ndarray) or frame.shape != image_shape or frame.dtype != np.uint8:
                raise ValueError(f'{name}: expected RGB uint8 {image_shape}')
        return state


@dataclass(frozen=True)
class ServiceInfo:
    model_id: str
    action_shape: tuple
    fps: float
    prompt_required: bool
    step: Optional[int] = None

    def as_dict(self):
        info = {
            'schema': SCHEMA,
            'model_id': self.model_id,
            'camera_names': list(CAMERAS),
            'image_shape': list(IMAGE_SHAPE),
            'image_encoding': IMAGE_ENCODING,
            'state_space': STATE_SPACE,
            'action_space': ACTION_SPACE,
            'action_shape': list(self.action_shape),
            'fps': self.fps,
            'prompt_required': self.prompt_required,
        }
        if self.step is not None:
            info['step'] = self.step
        return info


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def service_info(model_id, shape, fps, prompt_required, step=None):
    if not isinstance(model_id, str) or not model_id.strip() or len(model_id) > 180:
        raise ProtocolError('Invalid model_id')
    if (not isinstance(shape, list) or len(shape) != 2 or any(type(n) is not int for n in shape)
            or not 1 <= shape[0] <= MAX_ACTION_STEPS or shape[1] != DOF):
        raise ProtocolError(f'Expected action_shape [T, {DOF}] with 1 <= T <= {MAX_ACTION_STEPS}')
    if not finite_number(fps) or fps <= 0:
        raise ProtocolError('Expected a finite positive action fps')
    if type(prompt_required) is not bool:
        raise ProtocolError('Expected boolean prompt_required')
    if step is not None and (type(step) is not int or step < 0):
        raise ProtocolError('Expected a nonnegative checkpoint step')
    return ServiceInfo(model_id, tuple(shape), float(fps), prompt_required, step)


def parse_http_info(value):
    expected = {
        'schema': SCHEMA, 'camera_names': list(CAMERAS), 'image_shape': list(IMAGE_SHAPE),
        'image_encoding': IMAGE_ENCODING, 'state_space': STATE_SPACE, 'action_space': ACTION_SPACE,
    }
    for key, want in expected.items():
        if value.get(key) != want:
            raise ProtocolError(f'Service info {key} must be {want!r}')
    return service_info(value.get('model_id'), value.get('action_shape'), value.get('fps'),
                        value.get('prompt_required'), value.get('step'))


def validate_prompt(prompt, required):
    if not isinstance(prompt, str) or len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
        raise ValueError(f'Prompt must be text of at most {MAX_PROMPT_BYTES} UTF-8 bytes')
    if required and not prompt.strip():
        raise ValueError('This model requires a language instruction. Pass --prompt.')


def validate_actions(actions, shape):
    if not isinstance(actions, list) or len(actions) != shape[0]:
        raise ProtocolError(f'Expected a finite action chunk of shape {shape}')
    for row in actions:
        if not isinstance(row, list) or len(row) != shape[1] or not all(map(finite_number, row)):
            raise ProtocolError(f'Expected a finite action chunk of shape {shape}')


def decode_image(value):
    """Decode an HTTP image with a strict limit on the decompressed allocation."""
    if not isinstance(value, str):
        raise ValueError('Expected a base64 RGB image string')
    decoder = zlib.decompressobj()
    try:
        pixels = decoder.decompress(base64.b64decode(value, validate=True), IMAGE_BYTES + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError('Invalid compressed RGB image') from exc
    if len(pixels) != IMAGE_BYTES or not decoder.eof or decoder.unused_data:
        raise ValueError(f'Expected one RGB image with shape {IMAGE_SHAPE}')
    return np.frombuffer(pixels, dtype=np.uint8).reshape(IMAGE_SHAPE)
