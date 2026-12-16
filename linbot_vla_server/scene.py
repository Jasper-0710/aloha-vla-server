"""One operator's pickup box or placement point, independent of the model and robot."""
from collections import deque
from dataclasses import dataclass
from enum import Enum
from io import BytesIO
from threading import RLock
from time import monotonic
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

from aloha_vla_server.contracts import IMAGE_SHAPE, validate_prompt
from aloha_vla_server.http_server import RequestError

PICKUP_PROMPT = 'Pick up the object in the red box.'
PLACE_PROMPT = 'Place the object held in the gripper at the blue marked point.'
DEFAULT_PROMPTS = {'pickup': PICKUP_PROMPT, 'place': PLACE_PROMPT}
POINT_MODES = ('persistent', 'first_frame')
HEIGHT, WIDTH, _ = IMAGE_SHAPE
PANEL_SHAPE = (HEIGHT, WIDTH * 2, 3)


class HintLayout(str, Enum):
    REFERENCE_PANEL = 'reference_panel'
    NATIVE = 'native'

    @property
    def main_shape(self):
        return PANEL_SHAPE if self is HintLayout.REFERENCE_PANEL else IMAGE_SHAPE


class HintMode(str, Enum):
    AUTO = 'auto'
    ON = 'on'
    OFF = 'off'


def check_box(box):
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(x) is not int for x in box)
            or not (0 <= box[0] < box[2] < WIDTH and 0 <= box[1] < box[3] < HEIGHT)):
        raise ValueError('bbox_xyxy must be integer pixels 0 <= x1 < x2 < 640, 0 <= y1 < y2 < 480')
    return tuple(box)


def check_point(point):
    if (not isinstance(point, (list, tuple)) or len(point) != 2 or any(type(x) is not int for x in point)
            or not (0 <= point[0] < WIDTH and 0 <= point[1] < HEIGHT)):
        raise ValueError('point_xy must be integer pixels 0 <= x < 640, 0 <= y < 480')
    return tuple(point)


def marked(rgb, coordinates, mode='pickup'):
    """Match draw_hint in the three-camera training exporter, before JPEG encoding."""
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    if mode == 'place':
        x, y = check_point(coordinates)
        blue = (0, 100, 255)
        draw.ellipse((x-8, y-8, x+8, y+8), fill=blue, outline='white', width=2)
        draw.line((x-15, y, x+15, y), fill=blue, width=2)
        draw.line((x, y-15, x, y+15), fill=blue, width=2)
    else:
        draw.rectangle(check_box(coordinates), outline=(255, 0, 0), width=4)
    return np.asarray(image)


def training_jpeg(rgb):
    """Match the encoder used for newly drawn or composed training images."""
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format='JPEG', quality=95, subsampling=0)
    buf.seek(0)
    with Image.open(buf) as image:
        return np.asarray(image.convert('RGB'))


@dataclass(frozen=True)
class Target:
    clean_reference: np.ndarray
    marked_reference: np.ndarray
    coordinates: tuple
    prompt: str
    mode: str
    persistent: bool

    def panel(self, current, frame_index, *, hint_layout=HintLayout.REFERENCE_PANEL, hint_mode=HintMode.AUTO,
              for_model=False):
        hint_layout = HintLayout(hint_layout)
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError('frame_index must be a nonnegative integer')
        if current.shape != IMAGE_SHAPE or current.dtype != np.uint8:
            raise ValueError('Expected a native RGB main-camera frame')
        draw_live = hint_mode == HintMode.ON or (hint_mode == HintMode.AUTO and (self.persistent or frame_index == 0))
        if hint_layout is HintLayout.NATIVE and not draw_live:
            return current
        head = marked(current, self.coordinates, self.mode) if draw_live else current
        if hint_layout is HintLayout.REFERENCE_PANEL:
            reference = self.clean_reference if hint_mode == HintMode.OFF else self.marked_reference
            head = np.concatenate((reference, head), axis=1)
        return training_jpeg(head) if for_model else head


class Scene:
    """Keep displays and immutable RGB frames paired even while the feed advances."""
    def __init__(self, prompt=None, *, mode='pickup', hint_layout=HintLayout.REFERENCE_PANEL, release_point_mode=None):
        if mode not in DEFAULT_PROMPTS:
            raise ValueError('Expected pickup or place')
        if mode == 'place' and release_point_mode is None:
            release_point_mode = 'persistent'
        if release_point_mode is not None and (mode != 'place' or release_point_mode not in POINT_MODES):
            raise ValueError('release_point_mode is for place only and must be persistent or first_frame')
        self.mode = mode
        self.release_point_mode = release_point_mode
        self.coordinates_key = 'point_xy' if mode == 'place' else 'bbox_xyxy'
        self.visibility_key = 'point_mode' if mode == 'place' else 'box_mode'
        prompt = DEFAULT_PROMPTS[mode] if prompt is None else prompt
        validate_prompt(prompt, True)
        self.prompt = prompt
        self.hint_layout = HintLayout(hint_layout)
        self.lock = RLock()
        self.latest = None
        self._views = deque(maxlen=8)
        self._reset()

    def _reset(self):
        self.frozen_id = self.frozen = self.target = None
        self.revision = uuid4().hex
        self.hint_mode = HintMode.AUTO
        self.predictions = 0
        self._last_actions = None

    def check(self, revision):
        if revision != self.revision:
            raise RequestError(409, 'Target changed. Refresh the target and use a fresh observation.')

    def update(self, rgb, *, frame_id=None):
        if rgb.shape != IMAGE_SHAPE or rgb.dtype != np.uint8:
            raise ValueError('Expected 640x480 RGB uint8')
        image = rgb.copy()
        image.setflags(write=False)
        with self.lock:
            self.latest = (frame_id or uuid4().hex, image, monotonic())
            return self.latest[0]

    def view(self):
        with self.lock:
            if self.latest is None:
                raise RequestError(404, 'No camera frame yet')
            if not self._views or self._views[-1][0] != self.latest[0]:
                self._views.append(self.latest)
            return self.latest[:2]

    def freeze(self, revision, frame_id=None):
        with self.lock:
            self.check(revision)
            if self.latest is None:
                raise RequestError(428, 'Send a main-camera preview before freezing')
            frame = self.latest
            if frame_id is not None and frame_id != frame[0]:
                frame = next((v for v in self._views if v[0] == frame_id), None)
                if frame is None:
                    raise RequestError(409, 'Displayed frame expired. Freeze the current view again.')
            self._reset()
            self.frozen_id, self.frozen = frame[:2]
            return self.status()

    def _build_target(self, rgb, coordinates, prompt):
        coordinates = check_point(coordinates) if self.mode == 'place' else check_box(coordinates)
        prompt = self.prompt if prompt is None else prompt
        validate_prompt(prompt, True)
        return Target(rgb, marked(rgb, coordinates, self.mode), coordinates,
                      prompt, self.mode, self.release_point_mode == 'persistent')

    def submit(self, revision, rgb, coordinates, prompt=None):
        """Replace a target and its exact client reference in one revision change."""
        if rgb.shape != IMAGE_SHAPE or rgb.dtype != np.uint8:
            raise ValueError('Expected 640x480 RGB uint8')
        image = rgb.copy()
        image.setflags(write=False)
        target = self._build_target(image, coordinates, prompt)
        with self.lock:
            self.check(revision)
            self._reset()
            self._views.clear()
            self.frozen_id, self.frozen = uuid4().hex, image
            self.latest = (self.frozen_id, image, monotonic())
            self.target = target
            return self.status()

    def confirm(self, revision, coordinates, prompt=None):
        with self.lock:
            self.check(revision)
            if self.frozen is None or self.target is not None:
                raise RequestError(428, 'Freeze the image before selecting a target')
            self.target = self._build_target(self.frozen, coordinates, prompt)
            self.revision = uuid4().hex
            return self.status()

    def set_hint_mode(self, revision, value):
        with self.lock:
            self.check(revision)
            if self.frozen is None:
                raise RequestError(428, f'Freeze the image before setting {self.visibility_key}')
            self.hint_mode = HintMode(value)
            return self.status()

    set_box_mode = set_hint_mode  # Existing pickup callers.

    @property
    def settings(self):
        values = dict(mode=self.mode, hint_layout=self.hint_layout.value)
        if self.mode == 'place':
            values['release_point_mode'] = self.release_point_mode
        return values

    def _selection(self):
        return {self.visibility_key: self.hint_mode.value,
                self.coordinates_key: self.target.coordinates if self.target else None}

    def reset(self, revision):
        with self.lock:
            self.check(revision)
            self._reset()
            self._views.clear()
            return self.status()

    def status(self):
        with self.lock:
            return dict(**self.settings, **self._selection(),
                        revision=self.revision, stage='ready' if self.target else
                        ('frozen' if self.frozen is not None else 'live'),
                        prompt=self.target.prompt if self.target else self.prompt,
                        predictions=self.predictions,
                        frozen_id=self.frozen_id,
                        frame_id=self.latest[0] if self.latest else None,
                        age_ms=round((monotonic() - self.latest[2]) * 1000) if self.latest else None)

    def reference(self, revision):
        with self.lock:
            self.check(revision)
            if self.frozen is None:
                raise RequestError(404, 'No frozen reference')
            return self.target.marked_reference if self.target else self.frozen

    def panel(self, revision, current=None, frame_index=None, *, for_model=False, video_preview=False, trace=None):
        with self.lock:
            self.check(revision)
            target = self.target
            if not target:
                what = 'a placement point' if self.mode == 'place' else 'a box'
                raise RequestError(428, f'Freeze and confirm {what} at /, then send a fresh observation')
            hint_mode = self.hint_mode
            if current is None:
                current = self.latest[1]
            if frame_index is None:
                if video_preview:
                    # Seeking back to the frozen video frame restores its hint.
                    frame_index = int(self.latest[0] != self.frozen_id)
                else:
                    # Live ALOHA requests carry no episode index by default.
                    frame_index = int(self.predictions > 0)
            if trace is not None:
                # Snapshot the exact hint used here, even if the UI changes it during sampling.
                trace.update(**self._selection(),
                             frame_index=frame_index if type(frame_index) is int else None)
        head = target.panel(current, frame_index, hint_layout=self.hint_layout, hint_mode=hint_mode, for_model=for_model)
        return head, target.prompt

    def completed(self, revision, raw, filtered):
        with self.lock:
            self.check(revision)
            # Own the last pair even if the sampler or the caller reuses its buffer.
            self._last_actions = raw.copy(), filtered.copy()
            self.predictions += 1
            return self.predictions

    def action_trace(self, revision):
        with self.lock:
            self.check(revision)
            if self._last_actions is None:
                raise RequestError(404, 'No successful prediction for this target yet')
            chunk = self.predictions
            raw, filtered = self._last_actions
        return dict(revision=revision, chunk=chunk, raw=raw.tolist(), filtered=filtered.tolist())
