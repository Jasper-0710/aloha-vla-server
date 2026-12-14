"""Composition of existing replay safety planning and motor-command execution.

Only an explicit i key delegates setup motion/mode/torque changes to the original
initializer. Policy execution adds no driver startup, takeover, base control, RTC,
chunk shortening or automatic timeline slowdown. Optional arm slew reshapes only
within-chunk position targets at the same 50 Hz. Explicit first-frame alignment
is a separate bounded motion; it never plays a delayed policy chunk.
"""
from copy import copy

import numpy as np

from .alignment import (FirstFrameAlignment, PostAlignmentEntry, POST_ALIGNMENT_MAX_DELTA,
                        POST_ALIGNMENT_MAX_SECONDS, validate_entry_limits)
from .dependencies import executor_module
from .initialization import prepare_initialization, run_original_initialization

PERIOD = .02


class ExecutionNotReady(RuntimeError):
    """A start attempt failed before policy delivery; stay held for i/retry/exit."""


class PositionStepError(ValueError):
    """The original planner refused position targets at the fixed 50 Hz rate."""

    def __init__(self, original, diagnostics):
        self.diagnostics = diagnostics
        lines = [
            'POSITION TARGET CHECK: commands are absolute joint positions (rad). '
            'rad/s below is target-angle change / 0.020 s, not a velocity command.',
        ]
        for key, label in (('entry', 'Held target -> first predicted target'),
                           ('within_chunk', 'Between predicted targets')):
            rows = diagnostics[key]
            lines.append('%s: %d arm joint(s) exceed the step limit.' % (label, len(rows)))
            for row in rows:
                transition = ('held -> action[0]' if key == 'entry' else
                              'action[%d] -> action[%d]' %
                              (row['from_action_index'], row['to_action_index']))
                lines.append(
                    '  %s (%s): %.6f -> %.6f rad; delta=%+.6f rad; '
                    '|delta|/dt=%.6f rad/s > limit=%.6f rad/s' %
                    (row['joint'], transition, row['from_target_rad'], row['to_target_rad'],
                     row['delta_rad'], row['required_radps'], row['limit_radps']))
        lines.extend([
            'Original planner refusal:', str(original),
            'Inference keeps 50 Hz position control. The --allow_slowdown suggestion above '
            'belongs to the standalone replay script; this inference node has no such option. '
            'No targets from the rejected policy chunk were sent.',
        ])
        super().__init__('\n'.join(lines))


def position_step_diagnostics(module, args, limits, previous, motor):
    """Describe arm steps only; the original planner remains the safety authority."""
    lo, hi, velocity = limits
    # Match the planner's permitted clipping for diagnostics. This copy is never
    # returned to the controller or used to accept a rejected chunk.
    q = np.clip(np.vstack([previous, motor]), lo, hi)
    delta = np.diff(q, axis=0)
    required = np.abs(delta) / PERIOD
    caps = np.minimum(velocity, args.max_joint_speed)
    result = dict(entry=[], within_chunk=[])
    for key, start, stop in (('entry', 0, 1), ('within_chunk', 1, len(delta))):
        for joint in module.ARMS:
            step = start + int(np.argmax(required[start:stop, joint]))
            if required[step, joint] <= caps[joint] * (1 + 1e-10):
                continue
            result[key].append(dict(
                joint='%s/%s' % ('left' if joint < 7 else 'right', module.NAMES[joint % 7]),
                from_target_rad=float(q[step, joint]), to_target_rad=float(q[step + 1, joint]),
                delta_rad=float(delta[step, joint]), required_radps=float(required[step, joint]),
                limit_radps=float(caps[joint]), from_action_index=step - 1,
                to_action_index=step))
    return result


class ExistingExecutor:
    def __init__(self, directory, *, clip_to_limits=False, rate_limit_grippers=False,
                 rate_limit_arms=False, initializer_python=None,
                 entry_max_delta=POST_ALIGNMENT_MAX_DELTA, entry_max_seconds=POST_ALIGNMENT_MAX_SECONDS):
        self.entry_max_delta, self.entry_max_seconds = validate_entry_limits(entry_max_delta, entry_max_seconds)
        self.directory = directory
        self.initializer_python = initializer_python
        self.ready = self.needs_initialization = False
        self.initialization_attempts = self.initialization_successes = 0
        self.module = executor_module(directory)
        options = ['--task_name', 'flip_the_pillow', '--arms_only', '--no_takeover',
                   '--feedback_timeout', '.1', '--speed', '1']
        if clip_to_limits:
            options.append('--clip_to_limits')
        if rate_limit_grippers:
            options.append('--rate_limit_grippers')
        self.args, _ = self.module.parse_args(options)
        # Inference-only shaping: never pass this option to the original replay CLI.
        self.args.rate_limit_arms = rate_limit_arms
        self.backend = self.module.RosBackend(self.args)
        self.lock = self.module.ControlLock()
        self.lock_held = False

    def connect_ros(self):
        self.backend.connect_ros()
        return self.backend.rospy

    def _acquire(self):
        if not self.lock_held:
            self.lock.__enter__()
            self.lock_held = True

    def _reset_backend(self):
        old = self.backend
        old.close()
        self.backend = self.module.RosBackend(self.args)
        # Reuse the existing ROS node; never initialize a second rospy node.
        for attribute in ('rospy', 'master'):
            if hasattr(old, attribute):
                setattr(self.backend, attribute, getattr(old, attribute))
        self.ready = False

    def inspect(self):
        self._acquire()
        try:
            self.backend.inspect()  # Original live limits, modes, torque, pose and graph.
            self.backend.connect_commands()  # Connects without sending targets.
            self.ready = True
        except Exception:
            self._reset_backend()  # Drop partial subscribers/publishers before retry/setup.
            raise

    def start(self):
        if self.needs_initialization:
            raise ExecutionNotReady('Initialization is incomplete. Press i to initialize both pairs again.')
        try:
            if not self.ready:
                self.inspect()
            self.backend.check_graph()
            # Starting a request is read-only. Keep the existing hardware targets
            # while waiting; a refused first chunk must not change the hold pose.
            self.module.validate_start_pose(self.backend.current(), self.backend.limits)
        except (RuntimeError, ValueError) as exc:
            if not self.backend.active and not self.backend.fault:
                raise ExecutionNotReady(str(exc)) from exc
            raise

    def initialize(self, keyboard, log=print):
        # Validate the original source and Python before stopping/launching anything.
        setup, python = prepare_initialization(self.directory, self.initializer_python)
        self._acquire()
        self.stop()
        # Disconnect this controller and stop graph/watchdog threads before setup
        # creates its temporary publishers or reboots/reconfigures motors.
        self._reset_backend()
        self.needs_initialization = True
        self.initialization_attempts += 1
        try:
            if not run_original_initialization(setup, python, self.directory,
                                               keyboard, self.backend.check_graph, log):
                return False
            self.inspect()
            # Read-only verification. MasterPair.close() would write hold targets;
            # only unregister these temporary readers, since no master was released.
            masters = self.module.MasterPair(self.backend.rospy, self.args.feedback_timeout)
            try:
                masters.inspect()
                masters.verify_initialized_hold()
            finally:
                for subscription in masters.subs:
                    subscription.unregister()
        except BaseException:
            self._reset_backend()
            raise
        self.needs_initialization = False
        self.initialization_successes += 1
        log('INITIALIZED / HELD: both pairs verified; initialized torque remains enabled. '
            'No policy targets sent. Press s for a fresh inference, i to initialize again, q to exit.')
        return True

    def hold_tick(self):
        if self.backend.active:
            self.backend.send(self.backend.last_q, np.zeros(2))
        else:
            # Before the first accepted chunk, the driver's existing setpoints
            # remain in effect. Still check feedback/connections every tick.
            self.backend.health()

    def plan(self, raw_actions):
        with self.backend.guard:
            if self.backend.active:
                return checked_chunk(self.module, self.args, self.backend.limits,
                                     self.backend.last_q, raw_actions)
            # Validate against live feedback before arming the original backend.
            # It must stay inactive on rejection so stop()/close() cannot emit a
            # new feedback-derived hold target after an unsuccessful s attempt.
            checked_chunk(self.module, self.args, self.backend.limits,
                          self.backend.current(), raw_actions)
            if not self.args.arms_only or self.backend.base_pub is not None:
                raise RuntimeError('Deferred policy activation requires arm-only execution')
            previous = self.backend.last_q
            try:
                # Original activate() sends no arm targets and base_pub is None.
                # It seeds a fresh anchor; feedback may have changed since the
                # first check. Revalidate against that exact anchor under guard.
                self.backend.activate()
                return checked_chunk(self.module, self.args, self.backend.limits,
                                     self.backend.last_q, raw_actions)
            except BaseException:
                # No command was sent by this transaction. Do not call stop(),
                # which would publish a measured hold despite refusing the chunk.
                self.backend.active = False
                self.backend.last_q = previous
                raise

    def begin_alignment(self, raw_actions, speed=.2):
        """Validate the entire chunk internally, then arm a separate slow entry motion.

        Only the frozen first motor target is retained. The rest of this model
        reply is discarded; completion requires s and a new observation/query.
        """
        raw = np.asarray(raw_actions, dtype=np.float64)
        if raw.shape != (50, 14) or not np.isfinite(raw).all():
            raise ValueError('First-frame alignment requires a finite complete 50x14 chunk')
        first = raw[0].copy()
        first[self.module.GRIPPERS] *= self.module.GRIP_OPEN
        with self.backend.guard:
            self.backend.health()
            # Check clipping and EVERY within-chunk step with the original planner.
            # An invalid later step must not cause any first-frame movement.
            motor, report = checked_chunk(self.module, self.args, self.backend.limits, first, raw)
            caps = np.minimum(self.backend.limits[2], self.args.max_joint_speed)
            caps[self.module.GRIPPERS] = np.minimum(
                self.backend.limits[2][self.module.GRIPPERS], self.args.max_gripper_speed)
            def build(anchor):
                return FirstFrameAlignment(anchor, motor[0], self.backend.limits, caps, speed)
            anchor = self.backend.last_q if self.backend.active else self.backend.current()
            motion = build(anchor)
            if self.backend.active:
                return motion, report
            if not self.args.arms_only or self.backend.base_pub is not None:
                raise RuntimeError('First-frame alignment requires arm-only execution')
            previous = self.backend.last_q
            try:
                self.backend.activate()  # No arm target is written by activate().
                return build(self.backend.last_q), report
            except BaseException:
                self.backend.active = False
                self.backend.last_q = previous
                raise

    def feedback(self):
        return self.backend.current().copy()

    def begin_post_alignment_entry(self, raw_actions, time_budget):
        """Validate all 50 actions and a bounded entry before activating commands.

        Called only after a completed slow alignment and a separate operator s.
        All 50 targets are checked with the selected shaping; entry consumes freshness.
        """
        return self._begin_bounded_entry(raw_actions, time_budget, chunk_boundary=False)

    def begin_chunk_entry_transition(self, raw_actions, time_budget):
        """Connect an active boundary to all 50 checked, optionally shaped targets."""
        return self._begin_bounded_entry(raw_actions, time_budget, chunk_boundary=True)

    def _begin_bounded_entry(self, raw_actions, time_budget, *, chunk_boundary):
        context = 'Chunk entry' if chunk_boundary else 'Post-alignment entry'
        report_key = 'chunk_entry_transition' if chunk_boundary else 'post_alignment_entry'
        raw = np.asarray(raw_actions, dtype=np.float64)
        if raw.shape != (50, 14) or not np.isfinite(raw).all():
            raise ValueError(f'{context} requires a finite complete 50x14 chunk')
        first = raw[0].copy()
        first[self.module.GRIPPERS] *= self.module.GRIP_OPEN
        with self.backend.guard:
            self.backend.health()
            motor, report = checked_chunk(self.module, self.args, self.backend.limits, first, raw)
            caps = np.minimum(self.backend.limits[2], self.args.max_joint_speed)
            caps[self.module.GRIPPERS] = np.minimum(
                self.backend.limits[2][self.module.GRIPPERS], self.args.max_gripper_speed)

            def build(anchor):
                motion = PostAlignmentEntry(anchor, motor[0], self.backend.limits, caps,
                                            time_budget, context=context,
                                            max_delta=self.entry_max_delta,
                                            max_seconds=self.entry_max_seconds)
                return motor, motion, dict(report, **{report_key: dict(
                    duration_seconds=motion.duration, max_delta_rad=motion.max_delta,
                    max_delta_limit_rad=motion.max_delta_limit,
                    max_duration_limit_seconds=motion.max_seconds_limit,
                    peak_speed_caps_radps=motion.caps.tolist(),
                    start_motor_rad=motion.start.tolist(), target_motor_rad=motion.target.tolist())})

            if self.backend.active:
                return build(self.backend.last_q)
            if chunk_boundary:
                raise RuntimeError('Chunk entry requires an already active arm controller')
            build(self.backend.current())  # Rejection must not activate or write a hold.
            if not self.args.arms_only or self.backend.base_pub is not None:
                raise RuntimeError('Post-alignment entry requires arm-only execution')
            previous = self.backend.last_q
            try:
                self.backend.activate()
                return build(self.backend.last_q)  # Use the exact activated anchor.
            except BaseException:
                self.backend.active = False
                self.backend.last_q = previous
                raise

    def send(self, motor_target):
        self.backend.send(motor_target, np.zeros(2))

    def stop(self):
        self.backend.stop()

    def close(self):
        try:
            self.backend.close()
        finally:
            if self.lock_held:
                self.lock.__exit__(None, None, None)
                self.lock_held = False


def checked_chunk(module, args, limits, previous, raw_actions):
    raw_actions = np.asarray(raw_actions, dtype=np.float64)
    previous = np.asarray(previous, dtype=np.float64)
    if raw_actions.shape != (50, 14) or not np.isfinite(raw_actions).all():
        raise ValueError('Policy must return the entire finite 50x14 chunk')
    if previous.shape != (14,) or not np.isfinite(previous).all():
        raise ValueError('Missing legal current motor-command anchor')
    motor = raw_actions.copy()
    motor[:, module.GRIPPERS] *= module.GRIP_OPEN  # historical action conversion, from original executor.
    # Include the cross-chunk / first-command transition in the original speed
    # and gripper slew checks. These are action-horizon intervals, not fabricated
    # camera or proprio acquisition timestamps.
    q = np.vstack([previous, motor])
    data = dict(q=q, elapsed=np.arange(51, dtype=np.float64) * PERIOD,
                segments=np.zeros(51, dtype=np.int64), base=np.zeros((51, 2)))
    prepared = None
    arm_changes = {}
    if getattr(args, 'rate_limit_arms', False):
        # Let the original planner enforce position limits and perform its exact
        # optional clipping/gripper slew before shaping arms. Its provisional
        # time scale is discarded: only the second strict 1x plan can be sent.
        preparation_args = copy(args)
        preparation_args.allow_slowdown = True
        prepared = module.make_plan(data, preparation_args, limits)
        if len(prepared['parts']) != 1:
            raise ValueError('Inference cannot split a model chunk')
        q, arm_changes = limit_arm_targets(module, args, limits, prepared['parts'][0]['q'])
        data = dict(data, q=q)
    try:
        plan = module.make_plan(data, args, limits)
    except ValueError as exc:
        if 'timing cannot be replayed within velocity limits.' not in str(exc):
            raise
        raise PositionStepError(exc, position_step_diagnostics(
            module, args, limits, data['q'][0], data['q'][1:])) from exc
    if plan['speed'] != 1. or len(plan['parts']) != 1:
        raise ValueError('Inference cannot change 50 Hz timing or split a model chunk')
    motor = plan['parts'][0]['q'][1:]
    source_report = prepared if prepared is not None else plan
    return motor, dict(clipped=source_report['clipped'],
        gripper_changes=source_report['gripper_changes'], arm_changes=arm_changes,
        peak_motor_speed_radps=plan['output_peak'].tolist(),
        gripper_motor_targets_rad={side: dict(first=float(motor[0, joint]),
            last=float(motor[-1, joint]), min=float(motor[:, joint].min()),
            max=float(motor[:, joint].max()))
            for side, joint in zip(('left', 'right'), module.GRIPPERS)})


def limit_arm_targets(module, args, limits, q):
    """Causal arm slew within a chunk; first target and all grippers are preserved.

    q[0] is the command anchor, q[1] is the policy's first target. Leaving that
    entry unchanged ensures it still needs the normal start/entry validation.
    No extra frames or tail catch-up are appended; final position lag is reported.
    """
    cap = np.minimum(limits[2], args.max_joint_speed)[module.ARMS]
    if not np.isfinite(cap).all() or np.any(cap <= 0):
        raise ValueError('Arm slew requires finite positive live speed caps')
    limited = q.copy()
    step = cap * PERIOD
    for i in range(2, len(limited)):
        anchor = limited[i - 1, module.ARMS]
        limited[i, module.ARMS] = anchor + np.clip(q[i, module.ARMS] - anchor, -step, step)
    changes = {}
    for joint in module.ARMS:
        delta = np.abs(limited[1:, joint] - q[1:, joint])
        if np.any(delta > 1e-9):
            name = '%s/%s' % ('left' if joint < 7 else 'right', module.NAMES[joint % 7])
            changes[name] = dict(values=int(np.count_nonzero(delta > 1e-9)),
                max_target_change_rad=float(delta.max()), final_target_change_rad=float(delta[-1]))
    return limited, changes
