"""Bounded first-action alignment, separate from the model's 50 Hz rollout."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np

PERIOD = .02
ALIGNMENT_TOLERANCE = .05
ALIGNMENT_SETTLE_SECONDS = .3
ALIGNMENT_SETTLE_TIMEOUT = 5.
POST_ALIGNMENT_MAX_DELTA = .15
POST_ALIGNMENT_MAX_SECONDS = .1
ENTRY_DELTA_CEILING = .35
ENTRY_SECONDS_CEILING = .2


def validate_entry_limits(max_delta, max_seconds):
    for name, value, ceiling, units in (
            ('entry-max-delta', max_delta, ENTRY_DELTA_CEILING, 'rad'),
            ('entry-max-seconds', max_seconds, ENTRY_SECONDS_CEILING, 's')):
        if not math.isfinite(value) or not 0 < value <= ceiling:
            raise ValueError(f'--{name} must be finite and in (0, {ceiling:g}] {units}')
    return max_delta, max_seconds


class _SmoothPositionTransition:
    @property
    def moving(self):
        return self.index < self.steps

    def next_target(self):
        fraction = min(self.index + 1, self.steps) / self.steps
        blend = fraction * fraction * (3. - 2. * fraction)
        return self.start + blend * (self.target - self.start)


class FirstFrameAlignment(_SmoothPositionTransition):
    def __init__(self, start, target, limits, caps, speed=.2):
        self.start = np.array(start, dtype=np.float64, copy=True)
        self.target = np.array(target, dtype=np.float64, copy=True)
        lo, hi, _ = (np.asarray(part, dtype=np.float64) for part in limits)
        self.caps = np.minimum(np.asarray(caps, dtype=np.float64), speed)
        if not math.isfinite(speed) or not 0 < speed <= .3:
            raise ValueError('First-frame alignment speed must be in (0, 0.3] rad/s')
        for name, value in (('start', self.start), ('target', self.target), ('caps', self.caps)):
            if value.shape != (14,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid first-frame alignment {name}')
        if np.any(self.caps <= 0):
            raise ValueError('Missing positive live alignment velocity limits')
        if any(np.any(q < lo - 1e-9) or np.any(q > hi + 1e-9)
               for q in (self.start, self.target)):
            raise ValueError('First-frame alignment requires legal start and target motor positions')
        # Smoothstep's peak derivative is 1.5. Round UP to whole control periods.
        duration = max(2., float(np.max(1.5 * np.abs(self.target - self.start) / self.caps)))
        if duration > 60.:
            raise ValueError('First-frame alignment would take over 60s; use supervised setup first')
        self.steps = math.ceil(duration / PERIOD)
        self.duration = self.steps * PERIOD
        self.index = 0
        self.settled_since = None

    def reached(self, feedback, now):
        feedback = np.asarray(feedback, dtype=np.float64)
        if feedback.shape != (14,) or not np.isfinite(feedback).all():
            raise RuntimeError('Invalid feedback during first-frame alignment')
        if np.max(np.abs(feedback - self.target)) > ALIGNMENT_TOLERANCE:
            self.settled_since = None
            return False
        if self.settled_since is None:
            self.settled_since = now
        return now - self.settled_since >= ALIGNMENT_SETTLE_SECONDS


class PostAlignmentEntry(_SmoothPositionTransition):
    """Small fresh-query entry before an otherwise unchanged complete ACT chunk."""
    def __init__(self, start, target, limits, caps, time_budget, *, context="Post-alignment entry",
                 max_delta=POST_ALIGNMENT_MAX_DELTA, max_seconds=POST_ALIGNMENT_MAX_SECONDS):
        self.max_delta_limit, self.max_seconds_limit = validate_entry_limits(max_delta, max_seconds)
        self.start = np.array(start, dtype=np.float64, copy=True)
        self.target = np.array(target, dtype=np.float64, copy=True)
        self.caps = np.array(caps, dtype=np.float64, copy=True)
        lo, hi, _ = (np.asarray(part, dtype=np.float64) for part in limits)
        for value in (self.start, self.target, self.caps):
            if value.shape != (14,) or not np.isfinite(value).all():
                raise ValueError(f'{context} requires finite 14-motor positions/caps')
        if np.any(self.caps <= 0):
            raise ValueError(f'{context} requires positive live velocity caps')
        if any(np.any(q < lo - 1e-9) or np.any(q > hi + 1e-9)
               for q in (self.start, self.target)):
            raise ValueError(f'{context} requires legal start and target positions')
        self.max_delta = float(np.max(np.abs(self.target - self.start)))
        if self.max_delta > self.max_delta_limit + 1e-12:
            joint = int(np.argmax(np.abs(self.target - self.start)))
            names = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate', 'gripper')
            name = ('left' if joint < 7 else 'right') + '/' + names[joint % 7]
            raise ValueError(f'New first target differs by {self.max_delta:.6f} rad; '
                             f'{context.lower()} permits at most {self.max_delta_limit:g} rad. '
                             f'Largest difference: {name}, held={self.start[joint]:.6f}, '
                             f'target={self.target[joint]:.6f} rad. '
                             'Held; another large automatic alignment will not be started')
        # Smoothstep's derivative is at most 1.5. Never exceed live velocity caps
        # or spend seconds executing a prediction captured before this transition.
        duration = float(np.max(1.5 * np.abs(self.target - self.start) / self.caps))
        self.steps = max(1, math.ceil(duration / PERIOD))
        self.duration = self.steps * PERIOD
        if self.duration > self.max_seconds_limit + 1e-12:
            raise ValueError(f'{context} needs {self.duration:g}s at the live velocity caps; '
                             f'would exceed the {self.max_seconds_limit:g}s transition limit')
        if not math.isfinite(time_budget) or self.duration > time_budget + 1e-12:
            raise ValueError(f'Prediction freshness budget is too short for {context.lower()}; '
                             'no entry targets sent; s requests a fresh prediction')
        self.index = 0


def save_alignment(directory, motion, raw_first, camera_references):
    """Persist the frozen target before any alignment position is delivered."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'first_frame_{time.time_ns()}.json'
    record = dict(status='planned', created_at=datetime.now(timezone.utc).isoformat(),
                  raw_first_action=np.asarray(raw_first).tolist(),
                  raw_units='arm radians; grippers in historical normalized action units',
                  motor_units='all 14 motor positions in radians',
                  start_motor_rad=motion.start.tolist(), target_motor_rad=motion.target.tolist(),
                  peak_speed_caps_radps=motion.caps.tolist(), duration_seconds=motion.duration,
                  feedback_tolerance_rad=ALIGNMENT_TOLERANCE,
                  camera_references=camera_references)
    update_alignment(path, record, 'planned')
    return path, record


def update_alignment(path, record, status, **fields):
    record.update(status=status, **fields)
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.first_frame_', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
