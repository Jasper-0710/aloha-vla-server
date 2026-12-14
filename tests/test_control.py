from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from lingbot_pillow_inference.control import Rollout
from lingbot_pillow_inference.node import Pacer


class Clock:
    now = 10.
    def __call__(self):
        return self.now
    def step(self, dt=.02):
        self.now += dt


class Observations:
    source_color = 'BGR'
    def __init__(self, clock):
        self.clock, self.calls = clock, []
    def capture(self, include_images=False):
        self.calls.append(include_images)
        return SimpleNamespace(qpos=np.zeros(14), robot_timestamp=self.clock(),
            camera_observation={'frames': len(self.calls)}, recording_fields=lambda: {})
    def model_frames(self, obs):
        return {}


class Pool:
    def submit(self, function, *args, **kwargs):
        self.future = Future()
        return self.future
    def shutdown(self, **kwargs):
        self.closed = True


class Client:
    closed = False
    def predict(self, *args, **kwargs):
        raise AssertionError('Manual futures must be used in this state-machine test')
    def close(self):
        self.closed = True


class Executor:
    def __init__(self):
        self.targets, self.holds, self.stops, self.starts = [], 0, 0, 0
    def start(self):
        self.starts += 1
    def plan(self, raw):
        return raw, {}
    def send(self, target):
        self.targets.append(target.copy())
    def stop(self):
        self.stops += 1
    def hold_tick(self):
        self.holds += 1


def make_rollout(execute=True):
    clock = Clock()
    observations = Observations(clock)
    executor = Executor() if execute else None
    run = Rollout(observations, Client, executor, clock=clock, log=lambda _: None)
    run.pool.shutdown()
    run.pool = Pool()
    return run, clock, observations, executor


def reply(run, value=0.):
    run.future.set_result(dict(actions=np.full((50,14), value), round_trip_ms=1., inference_ms=1.))


def test_no_motion_before_start_and_query_wait_is_hold():
    run, clock, obs, executor = make_rollout()
    try:
        run.tick()
        assert obs.calls == [] and executor.targets == []
        run.key('s')
        run.tick()
        assert obs.calls == [True, False]
        assert executor.holds == 1 and executor.targets == []
        reply(run)
        run.tick()
        assert executor.holds == 2 and executor.targets == []
        clock.step()
        run.tick()
        assert len(executor.targets) == 1
    finally:
        run.close()


def test_entire_50_action_chunk_then_new_observation_no_prefetch():
    run, clock, obs, executor = make_rollout()
    try:
        run.key('s')
        reply(run)
        run.tick()
        for _ in range(49):
            clock.step()
            run.tick()
        assert len(executor.targets) == 49
        assert obs.calls.count(True) == 1
        clock.step()
        run.tick()
        assert len(executor.targets) == 50
        assert obs.calls.count(True) == 2 and run.state == 'QUERYING'
    finally:
        run.close()


def test_pause_discards_late_reply_and_resume_captures_fresh():
    run, clock, obs, executor = make_rollout()
    try:
        run.key('s')
        old_future, old_client = run.future, run.client
        # Simulate already-running RPC, whose completion cannot be Future.cancel-ed.
        old_future.set_running_or_notify_cancel()
        run.key('p')
        assert old_client.closed and run.state == 'HELD'
        old_future.set_result(dict(actions=np.ones((50,14)), round_trip_ms=1., inference_ms=1.))
        run.tick()
        assert executor.targets == []
        clock.step()
        run.key('s')
        assert run.future is not old_future and obs.calls.count(True) == 2
        reply(run, .1)
        run.tick()
        clock.step()
        run.tick()
        np.testing.assert_array_equal(executor.targets[0], np.full(14, .1))
    finally:
        run.close()


def test_stale_or_nonfinite_reply_never_delivered():
    for invalid in ('stale', 'nan'):
        run, clock, _, executor = make_rollout()
        try:
            run.key('s')
            reply(run, np.nan if invalid == 'nan' else 0.)
            if invalid == 'stale':
                clock.step(.31)
            with pytest.raises(RuntimeError):
                run.tick()
            assert executor.targets == []
        finally:
            run.close()


def test_timeout_holds_and_shadow_has_no_execution_object():
    run, clock, obs, _ = make_rollout(False)
    try:
        run.key('s')
        reply(run)
        run.tick()
        clock.step(15.)
        run.tick()
        assert run.state == 'HELD' and run.executor is None
    finally:
        run.close()


def test_capture_fault_during_chunk_prevents_next_target():
    run, clock, obs, executor = make_rollout()
    try:
        run.key('s')
        reply(run)
        run.tick()
        obs.capture = lambda **kwargs: (_ for _ in ()).throw(RuntimeError('stale camera'))
        with pytest.raises(RuntimeError, match='stale camera'):
            run.tick()
        assert executor.targets == []
    finally:
        run.close()


def test_cleanup_cancels_rpc_even_if_stop_raises():
    run, clock, obs, executor = make_rollout()
    run.key('s')
    client = run.client
    def fail():
        raise RuntimeError('stop failed')
    executor.stop = fail
    with pytest.raises(RuntimeError, match='stop failed'):
        run.close()
    assert client.closed and run.pool.closed and run.state == 'HELD'


def test_pacer_does_not_catch_up_and_rejects_large_lateness():
    clock = Clock()
    pacer = Pacer(clock)
    assert pacer.due(False)
    clock.step(.03)
    assert pacer.due(True)
    assert not pacer.due(True)
    assert pacer.remaining() == pytest.approx(.02)
    clock.step(.1)
    with pytest.raises(RuntimeError, match='instead of catching up'):
        pacer.due(True)


def test_ros_observation_rgb_is_passed_to_worker_without_implicit_bgr_swap():
    run, _, observations, _ = make_rollout(False)
    observations.source_color = 'RGB'
    supplied = {}
    def submit(function, *args, **kwargs):
        supplied.update(kwargs)
        return Future()
    run.pool.submit = submit
    try:
        run.key('s')
        assert supplied['source_color'] == 'RGB'
    finally:
        run.close()


def test_expired_prediction_reports_age_limit_and_rpc_failure():
    run, clock, _, executor = make_rollout()
    try:
        run.key('s')
        run.future.set_exception(TimeoutError('request deadline reached'))
        clock.step(.32)
        with pytest.raises(RuntimeError, match=r'320.0ms > 300.0ms; RPC TimeoutError'):
            run.tick()
        assert executor.targets == []
    finally:
        run.close()


def test_initial_pose_start_refusal_stays_held_without_request_or_targets():
    from lingbot_pillow_inference.execution import ExecutionNotReady
    run, _, observations, executor = make_rollout()
    def refuse():
        raise ExecutionNotReady('Current arm pose is outside model limits')
    executor.start = refuse
    try:
        run.key('s')
        assert run.state == 'HELD' and run.future is None
        assert observations.calls == [] and executor.targets == []
        run.key('q')
        assert run.state == 'EXIT'
    finally:
        run.close()


def test_rejected_policy_chunk_holds_discards_and_resumes_with_fresh_observation():
    run, clock, observations, executor = make_rollout()
    def refuse(raw):
        raise ValueError('position step exceeds original limits')
    executor.plan = refuse
    try:
        run.key('s')
        reply(run, 100.)
        run.tick()
        assert run.state == 'HELD' and run.chunk is None and run.future is None
        assert executor.targets == [] and executor.stops == 1
        executor.plan = lambda raw: (raw, {})
        clock.step()
        run.key('s')
        assert observations.calls.count(True) == 2
        reply(run, .01)
        run.tick()
        clock.step()
        run.tick()
        np.testing.assert_array_equal(executor.targets, [np.full(14, .01)])
    finally:
        run.close()


@pytest.mark.parametrize('failed', [False, True])
def test_i_discards_active_policy_and_stays_held_after_setup(failed):
    from lingbot_pillow_inference.node import initialize_from_key
    run, _, _, executor = make_rollout()
    run.key('s')
    old_client = run.client
    logs = []
    def initialize(keyboard, log):
        assert run.state == 'HELD' and run.chunk is None and run.future is None
        assert old_client.closed and executor.targets == []
        if failed:
            raise RuntimeError('right driver missing')
    executor.initialize = initialize
    try:
        initialize_from_key(run, executor, object(), logs.append)
        assert run.state == 'HELD' and executor.targets == []
        assert bool(logs) is failed
    finally:
        run.close()
