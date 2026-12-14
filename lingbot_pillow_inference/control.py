"""Testable keyboard/async-query state machine, independent of ROS and Torch."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time

import numpy as np

from .alignment import ALIGNMENT_SETTLE_TIMEOUT, save_alignment, update_alignment
from .execution import ExecutionNotReady, PERIOD, PositionStepError


class Rollout:
    def __init__(self, observations, client_factory, executor=None, *, max_prediction_age=.3,
                 max_duration=15., log=print, clock=time.monotonic, align_first_frame=False,
                 alignment_speed=.2, alignment_log_dir=None, transition_chunk_entry=False):
        self.observations, self.client_factory, self.executor = observations, client_factory, executor
        self.max_prediction_age, self.max_duration, self.log, self.clock = max_prediction_age, max_duration, log, clock
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pillow-inference')
        self.state = 'HELD'
        self.future = self.client = None
        self.chunk = None
        self.index = self.chunks = self.sent = 0
        self.started = None
        self.query_started = None
        self.query_state = None
        self.query_metadata = None
        self.align_first_frame, self.alignment_speed = align_first_frame, alignment_speed
        self.alignment_log_dir = Path(alignment_log_dir or os.environ.get(
            'FLASH_ALOHA_LOG_DIR', str(Path.home() / 'aloha_pillow_logs'))) / 'first_frame_alignment'
        self.alignment = self.alignment_file = self.alignment_record = None
        self.alignment_started = None
        self.alignment_completed = False
        self.alignment_sent = 0
        self.entry = None
        self.entry_sent = self.chunk_entry_sent = 0
        self.transition_chunk_entry = transition_chunk_entry

    def _query(self):
        observation = self.observations.capture(include_images=True)
        self.client = self.client_factory()
        # The worker uses this observation's owned pixels and state only. It may
        # never look up a newer image, state or clock to populate this request.
        self.query_started = observation.robot_timestamp
        self.query_state = observation.qpos.copy()
        self.query_metadata = observation.camera_observation
        self.future = self.pool.submit(self.client.predict, observation.qpos,
            self.observations.model_frames(observation), source_color=self.observations.source_color,
            capture_fields=observation.recording_fields())
        self.state = 'QUERYING'

    def start(self):
        if self.state != 'HELD':
            return
        if self.executor:
            try:
                self.executor.start()
            except ExecutionNotReady as exc:
                self.log(f'HELD / START REFUSED: {exc}\n'
                         'No policy targets sent. Press i for original initialization, '
                         's to retry after correction, q to exit.')
                return
        self.started = self.clock()
        self.chunks = self.sent = 0
        self.log('QUERYING: fresh observation; initial arm commands wait for an accepted chunk. '
                 'p / Space holds, q exits.')
        self._query()

    def pause(self, reason='operator pause', *, alignment_status='cancelled'):
        # Stop delivery before invalidating the pending network work. Old replies
        # and remaining actions are never reused when s starts the next rollout.
        try:
            if self.executor:
                self.executor.stop()
        finally:
            if self.alignment_file is not None:
                try:
                    update_alignment(self.alignment_file, self.alignment_record,
                                     alignment_status, stop_reason=reason)
                except OSError as exc:
                    self.log(f'Could not update alignment record: {exc}')
            self.alignment = self.alignment_file = self.alignment_record = None
            if self.client:
                self.client.close()
            if self.future:
                self.future.cancel()
            self.future = self.client = self.chunk = None
            self.entry = None
            self.index = 0
            self.state = 'HELD'
            self.log(f'HELD: {reason}; all predicted actions discarded. s queries a fresh observation.')

    def reset_alignment(self):
        # A new explicit hardware initialization permits a new initial alignment.
        self.alignment_completed = False

    def _begin_alignment(self, raw):
        motion, report = self.executor.begin_alignment(raw, self.alignment_speed)
        path, record = save_alignment(self.alignment_log_dir, motion, raw[0], self.query_metadata)
        self.alignment, self.alignment_file, self.alignment_record = motion, path, record
        self.alignment_started = self.clock()
        self.chunk = None
        self.state = 'ALIGNING'
        self.log(dict(first_frame_alignment='saved', record_file=str(path),
                      duration_seconds=motion.duration,
                      peak_speed_caps_radps=motion.caps.tolist(),
                      start_motor_rad=motion.start.tolist(), target_motor_rad=motion.target.tolist(),
                      max_delta_rad=float(np.max(np.abs(motion.target - motion.start))), **report))
        self.log('ALIGNING FIRST FRAME: slow motion to the saved first predicted target; '
                 'p / Space holds, q exits. Completion holds for s and a NEW prediction. '
                 'This is joint interpolation, not collision avoidance.')
        # Leave one complete control period before the first moving target.
        self.executor.hold_tick()

    def _alignment_tick(self):
        motion, now = self.alignment, self.clock()
        if now - self.alignment_started > motion.duration + ALIGNMENT_SETTLE_TIMEOUT:
            self.pause('first-frame alignment timed out; measured positions did not settle',
                       alignment_status='failed')
            return
        if motion.moving:
            self.executor.send(motion.next_target())
            motion.index += 1
            self.alignment_sent += 1
            return
        self.executor.hold_tick()
        feedback = self.executor.feedback()
        if motion.reached(feedback, now):
            self.alignment_record['settled_motor_rad'] = feedback.tolist()
            self.alignment_completed = True
            self.pause('FIRST FRAME ALIGNED: measured positions settled; press s to capture '
                       'new images and infer again. The saved chunk will not be replayed',
                       alignment_status='completed')

    def _check_entry_freshness(self):
        if self.clock() - self.query_started > self.max_prediction_age:
            raise RuntimeError('Prediction observation aged out before the first policy action; '
                               'entry and its predicted chunk are discarded')

    def _entry_tick(self):
        self._check_entry_freshness()
        self.executor.send(self.entry.next_target())
        self.entry.index += 1
        if self.chunks > 1:
            self.chunk_entry_sent += 1
        else:
            self.entry_sent += 1
        if not self.entry.moving:
            self.entry = None
            self.state = 'RUNNING'
            label = 'CHUNK ENTRY' if self.chunks > 1 else 'POST-ALIGNMENT ENTRY'
            self.log(f'{label} COMPLETE: the full fresh 50-action chunk starts '
                     'on the next 20ms tick; p / Space holds, q exits.')

    def key(self, key):
        if key in ('q', 'e', '\x1b', '\x03'):
            self.pause('operator exit')
            self.state = 'EXIT'
        elif key in ('p', ' '):
            if self.state != 'HELD':
                self.pause()
        elif key == 's':
            self.start()

    def tick(self):
        if self.state in ('HELD', 'EXIT'):
            return
        if self.state != 'ALIGNING' and self.clock() - self.started >= self.max_duration:
            self.pause(f'{self.max_duration:g}s rollout limit reached; task success is not automatically detected')
            return
        # The selected observation source validates images and the one-result-per-arm
        # state on EVERY active 50 Hz tick, even while playing a cached chunk.
        self.observations.capture(include_images=False)
        if self.state == 'ALIGNING':
            self._alignment_tick()
            return
        if self.state == 'ENTERING':
            self._entry_tick()
            return
        if self.state == 'QUERYING':
            if self.clock() - self.query_started > self.max_prediction_age:
                elapsed = self.clock() - self.query_started
                detail = 'pending'
                if self.future.done():
                    try:
                        result = self.future.result()
                        detail = f"completed, round_trip_ms={result['round_trip_ms']:.1f}"
                    except Exception as exc:
                        detail = f'{type(exc).__name__}: {exc}'
                raise RuntimeError(f'Prediction observation aged out: {elapsed*1000:.1f}ms > '
                                   f'{self.max_prediction_age*1000:.1f}ms; RPC {detail}; '
                                   'no delayed chunk will be applied')
            if not self.future.done():
                if self.executor:
                    self.executor.hold_tick()
                return
            result = self.future.result()
            self.future = None
            self.client.close()
            self.client = None
            raw = np.asarray(result['actions'], dtype=np.float64)
            if raw.shape != (50, 14) or not np.isfinite(raw).all():
                raise RuntimeError('Incomplete/nonfinite model chunk')
            age = self.clock() - self.query_started
            if age > self.max_prediction_age:
                raise RuntimeError('Prediction arrived too late')
            plan_report = {}
            self.chunk = raw
            if self.executor:
                try:
                    self.chunk, plan_report = self.executor.plan(raw)
                except ValueError as exc:
                    initial_entry = self.align_first_frame and self.chunks == 0
                    boundary_entry = self.transition_chunk_entry and self.chunks > 0
                    if isinstance(exc, PositionStepError) and (initial_entry or boundary_entry):
                        try:
                            if initial_entry and not self.alignment_completed:
                                self._begin_alignment(raw)
                                return
                            # Reserve a tick for the first policy action plus one
                            # tick of scheduling margin. No stale chunk after a ramp.
                            budget = self.max_prediction_age - (
                                self.clock() - self.query_started) - 2 * PERIOD
                            begin = (self.executor.begin_chunk_entry_transition if boundary_entry
                                     else self.executor.begin_post_alignment_entry)
                            self.chunk, self.entry, plan_report = begin(raw, budget)
                            exc = None
                        except ValueError as alignment_error:
                            exc = alignment_error
                    if exc is not None:
                        self.pause('policy position/step check refused this chunk')
                        self.log(f'POLICY CHUNK REFUSED: {exc}\n'
                                 'No targets from this chunk were sent. Held; i initializes, '
                                 's requests a fresh prediction, q exits for external teleoperation.' +
                                 (' First-frame alignment already completed; only a bounded fresh '
                                  'entry is permitted, not another large automatic alignment.'
                                  if self.alignment_completed else ''))
                        return
            self.index = 0
            self.chunks += 1
            self.state = 'ENTERING' if self.entry is not None else 'RUNNING'
            self.log(dict(chunk=self.chunks, round_trip_ms=result['round_trip_ms'],
                          model_ms=result['inference_ms'], observation_to_command_ms=age*1000,
                          image_transport=result.get('image_transport', 'native'),
                          image_codec=result.get('image_codec', 'raw'),
                          image_payload_bytes=result.get('image_payload_bytes'),
                          image_encode_ms=result.get('image_encode_ms'),
                          image_decode_ms=result.get('image_decode_ms'),
                          raw_action_min=raw.min(axis=0).tolist(),
                          raw_action_max=raw.max(axis=0).tolist(),
                          first_arm_jump_rad=(raw[0, [0,1,2,3,4,5,7,8,9,10,11,12]] -
                              self.query_state[[0,1,2,3,4,5,7,8,9,10,11,12]]).tolist(),
                          camera_references=self.query_metadata,
                          raw_gripper_min=raw[:, [6, 13]].min(axis=0).tolist(),
                          raw_gripper_max=raw[:, [6, 13]].max(axis=0).tolist(), **plan_report))
            if self.entry is not None:
                label = 'CHUNK ENTRY' if self.chunks > 1 else 'POST-ALIGNMENT ENTRY'
                self.log(f'{label}: short position transition to the NEW first '
                         'target, then all 50 checked actions at 50 Hz. p / Space holds, q exits.')
            # A query-wait tick is a hold tick. The first new action is due on
            # the NEXT 20ms tick, leaving a full speed budget after the hold.
            if self.executor:
                self.executor.hold_tick()
            return
        if self.index == 0:
            self._check_entry_freshness()
        if self.executor:
            self.executor.send(self.chunk[self.index])
        self.index += 1
        self.sent += 1
        if self.index == 50:
            # Synchronous non-RTC ACT: hold at the boundary during the NEXT
            # inference request. No early observation, stale prefetch, shortened
            # chunk or implicit RTC is used to conceal inference/network delay.
            self.chunk = None
            self._query()

    def close(self):
        try:
            self.pause('shutdown')
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
