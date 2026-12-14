"""Robot-side ROS observation/LingBot-VLA 2.0 execution node. Default: zero-command shadow."""
import argparse
import json
import math
import select
import signal
import sys
import termios
import time
import tty

from .alignment import (POST_ALIGNMENT_MAX_DELTA, POST_ALIGNMENT_MAX_SECONDS,
                        ENTRY_DELTA_CEILING, ENTRY_SECONDS_CEILING, validate_entry_limits)
from .control import Rollout
from .dependencies import flash_root
from .execution import ExistingExecutor, PERIOD
from .robot import RosStates, StandardObservations
from .ros_camera import ROS_CAPTURE_KIND, ROS_TOPICS, RosCameras, RosObservations
from .site import DEFAULT_SITE, load_site
from .wire import Client


def event(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, dict)
          else value, flush=True)


class Keyboard:
    def __enter__(self):
        if not sys.stdin.isatty():
            raise RuntimeError('Interactive control needs a terminal; SSH requires ssh -t')
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)  # ISIG stays enabled: Ctrl+C always requests cleanup.
        return self

    def read(self, timeout):
        if select.select([self.fd], [], [], max(0., timeout))[0]:
            return sys.stdin.read(1)
        return None

    def __exit__(self, *args):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


class Pacer:
    """Nominal 50 Hz, no catch-up bursts after late work or scheduling pauses."""
    def __init__(self, clock=time.monotonic, max_lateness=.04):
        self.clock, self.max_lateness = clock, max_lateness
        self.deadline = clock()
        self.intervals = []
        self.last = None

    def reset(self):
        """Arm a fresh schedule after explicit setup, before control ticks start."""
        self.deadline = self.clock()
        self.last = None

    def remaining(self):
        return max(0., self.deadline - self.clock())

    def due(self, active):
        now = self.clock()
        if now < self.deadline:
            return False
        if active and now - self.deadline > self.max_lateness:
            raise RuntimeError('50 Hz loop is late by more than 40 ms; stopped instead of catching up')
        if active and self.last is not None:
            self.intervals.append(now - self.last)
        self.last = now if active else None
        self.deadline = now + PERIOD
        return True


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flash-root')
    parser.add_argument('--site-config', default=str(DEFAULT_SITE))
    parser.add_argument('--camera-source', choices=('ros', 'shared'), help='Default: site camera_source (ros); shared keeps the original Flash source')
    parser.add_argument('--image-transport', choices=('native_zlib', 'native'), default='native_zlib',
                        help='Native lossless frames; training-matched LingBot resize runs on the server')
    parser.add_argument('--executor-dir', default='/home/robot/interbotix_ws/src/mobile-aloha/aloha_scripts')
    parser.add_argument('--initializer-python', help='Original aloha Python for i initialization; default ~/miniconda3/envs/aloha/bin/python')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Physical arm targets only after s; requires verified site')
    mode.add_argument('--check', action='store_true', help='One read-only observation and server handshake, then exit')
    mode.add_argument('--check-cameras', action='store_true', help='Read-only ROS image check; no GPU connection or arm commands')
    parser.add_argument('--shadow-seconds', type=float, help='Noninteractive zero-command shadow only')
    parser.add_argument('--max-duration', type=float, default=15., help='One rollout time limit, seconds')
    parser.add_argument('--max-prediction-age', type=float, default=.3, help='Maximum observation-to-chunk age, seconds')
    parser.add_argument('--rpc-timeout', type=float, default=.3, help='Total request deadline, seconds')
    parser.add_argument('--clip-to-limits', action='store_true', help='Explicit original executor clipping; reported per chunk')
    parser.add_argument('--rate-limit-grippers', action='store_true', help='Explicit original gripper slew; no timeline slowdown')
    parser.add_argument('--rate-limit-arms', action='store_true',
                        help='Explicit within-chunk arm position slew at 50 Hz; first target unchanged; final targets may lag')
    parser.add_argument('--align-first-frame', action='store_true',
                        help='Slowly align once and hold; s requests a fresh chunk with a bounded small entry')
    parser.add_argument('--transition-chunk-entry', action='store_true',
                        help='Allow bounded entries at later chunk boundaries (default <=0.15rad, <=0.1s)')
    parser.add_argument('--entry-max-delta', type=float, default=POST_ALIGNMENT_MAX_DELTA,
                        help=f'Entry maximum motor-position difference in (0, {ENTRY_DELTA_CEILING:g}] rad; default 0.15')
    parser.add_argument('--entry-max-seconds', type=float, default=POST_ALIGNMENT_MAX_SECONDS,
                        help=f'Entry maximum transition duration in (0, {ENTRY_SECONDS_CEILING:g}] s; default 0.1; live caps and freshness still apply')
    parser.add_argument('--alignment-speed', type=float, default=.2,
                        help='First-frame alignment motor rad/s ceiling in (0, 0.3], default 0.2')
    args = parser.parse_args(argv)
    for name in ('max_duration', 'max_prediction_age', 'rpc_timeout', 'shadow_seconds'):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error('--' + name.replace('_', '-') + ' must be finite and positive')
    if not math.isfinite(args.alignment_speed) or not 0 < args.alignment_speed <= .3:
        parser.error('--alignment-speed must be finite and in (0, 0.3] rad/s')
    if args.align_first_frame and not args.execute:
        parser.error('--align-first-frame requires --execute')
    if args.transition_chunk_entry and not args.execute:
        parser.error('--transition-chunk-entry requires --execute')
    try:
        validate_entry_limits(args.entry_max_delta, args.entry_max_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.entry_max_delta != POST_ALIGNMENT_MAX_DELTA or
            args.entry_max_seconds != POST_ALIGNMENT_MAX_SECONDS):
        if not args.execute or not (args.align_first_frame or args.transition_chunk_entry):
            parser.error('Entry limits require --execute and --align-first-frame or --transition-chunk-entry')
    if args.host not in ('127.0.0.1', 'localhost') or not 1 <= args.port <= 65535:
        parser.error('Use loopback port 1..65535 and the SSH reverse tunnel')
    if (args.execute or args.check or args.check_cameras) and args.shadow_seconds is not None:
        parser.error('--shadow-seconds cannot be combined with --execute or check modes')
    if (args.clip_to_limits or args.rate_limit_grippers or args.rate_limit_arms) and not args.execute:
        parser.error('Action reshaping flags are only for --execute; shadow displays the original outputs')
    return args


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def initialize_from_key(rollout, executor, keyboard, log=event):
    rollout.pause('explicit i initialization; pending policy actions discarded')
    try:
        if executor.initialize(keyboard, log=log):
            rollout.reset_alignment()
    except Exception as exc:
        log(f'INITIALIZATION FAILED / HELD: {type(exc).__name__}: {exc}\n'
            'No automatic inference or additional setup. Correct the issue, '
            'then i retries both pairs; q exits.')


def main(argv=None):
    args = arguments(argv)
    flash_root(args.flash_root)
    site = load_site(args.site_config, execute=args.execute)
    source = args.camera_source or site.get('camera_source', 'ros')
    if args.check_cameras and source != 'ros':
        raise ValueError('--check-cameras requires --camera-source ros')
    from contracts import capture_gc
    capture_gc.pause_for_stream()
    executor = states = observations = rollout = None
    pacer = None
    try:
        if args.execute:
            executor = ExistingExecutor(args.executor_dir, clip_to_limits=args.clip_to_limits,
                                         rate_limit_grippers=args.rate_limit_grippers,
                                         rate_limit_arms=args.rate_limit_arms,
                                         initializer_python=args.initializer_python,
                                         entry_max_delta=args.entry_max_delta,
                                         entry_max_seconds=args.entry_max_seconds)
            rospy = executor.connect_ros()
        else:
            import rospy
            rospy.init_node('aloha_pillow_shadow', anonymous=True, disable_signals=True)
        if rospy.get_param('/use_sim_time', False):
            raise RuntimeError('Live observations require /use_sim_time=false')
        event(dict(mode='execute' if args.execute else 'shadow',
                   command_publishers=0, physical_execution_requested=args.execute, base_action=False,
                   camera_source=source,
                   camera_mapping=(site.get('camera_ros_topics', ROS_TOPICS) if source == 'ros'
                                   else site['camera_cache_mapping']),
                   image_transport=args.image_transport, camera_identity_verified=site['physical_camera_mapping_verified'],
                   source_live_deployment_ready=False))
        if args.check_cameras:
            observations = RosCameras(rospy, site.get('camera_ros_topics', ROS_TOPICS))
            event(dict(camera_check=observations.wait_ready()))
            event('ROS CAMERA CHECK PASSED. No GPU connection, arm state reads or command publishers.')
            return 0
        hello = Client(args.host, args.port, args.rpc_timeout, args.image_transport)
        try:
            identity = hello.hello()
            event(dict(server_identity=identity))
            if source == 'ros' and ROS_CAPTURE_KIND not in identity.get('supported_capture_kinds', []):
                raise RuntimeError('Restart the updated GPU server: it does not advertise ROS recorder observations')
        finally:
            hello.close()
        # Every new per-chunk client must use the model accepted at node startup.
        # A GPU restart cannot silently mix checkpoints within an active rollout.
        factory = lambda: Client(args.host, args.port, args.rpc_timeout, args.image_transport,
                                 expected_checkpoint_sha256=identity['checkpoint_sha256'],
                                 expected_policy_sha256=identity['policy_sha256'])
        states = RosStates(rospy)
        states.wait_ready()
        observations = (RosObservations(states, site.get('camera_ros_topics', ROS_TOPICS))
                        if source == 'ros' else StandardObservations(states, site['camera_cache_mapping']))
        first = observations.capture(include_images=True)
        # Checks native shapes without changing pixels or taking another snapshot.
        for name, pixels in observations.model_frames(first).items():
            if pixels.shape != (480, 640, 3) or str(pixels.dtype) != 'uint8':
                raise RuntimeError(f'{name}: incompatible native frame {pixels.shape}/{pixels.dtype}')
        event(dict(observation_ready=True, camera_source=source,
                   standard_capture_ready=(source == 'shared'),
                   source_color=observations.source_color, camera_references=first.camera_observation))
        del first
        if args.check:
            event('READ-ONLY CHECK PASSED. No command publishers, targets, torque or mode writes.')
            return 0
        if executor:
            # Keep i reachable even when the measured initial pose/mode/torque
            # needs original setup. s still requires the full original inspection.
            event(dict(command_publishers=0, physical_target_count=0,
                       waiting_for_key='i initializes; s checks hardware then starts'))
        rollout = Rollout(observations, factory, executor,
                          max_prediction_age=args.max_prediction_age,
                          max_duration=args.shadow_seconds or args.max_duration, log=event,
                          align_first_frame=args.align_first_frame, alignment_speed=args.alignment_speed,
                          transition_chunk_entry=args.transition_chunk_entry)
        event('HELD: ' + ('i initializes both master/follower pairs then holds; ' if executor else '') +
              's queries and starts; p / Space holds; q / e / Esc / Ctrl+C exits. '
              'Initialization only runs after i; task success is not automatically detected. ' +
              ('First-frame alignment enabled: slow alignment holds for s; a new prediction may use '
               f'a <={args.entry_max_delta:g}rad, <={args.entry_max_seconds:g}s entry '
               'within the original velocity/freshness limits. '
               if args.align_first_frame else '') +
              (f'Chunk boundary transitions enabled: <={args.entry_max_delta:g}rad and '
               f'<={args.entry_max_seconds:g}s within original '
               'velocity/freshness limits; complete 50-action chunks are preserved. '
               if args.transition_chunk_entry else '') +
              ('Arm position slew enabled: within-chunk arm targets may change or lag; '
               'first target and 50 Hz timing stay unchanged. Per-joint changes are reported. '
               if args.rate_limit_arms else '') +
              'Every chunk has 50 actions at nominal 50 Hz; inference waits add boundary hold time.')
        pacer = Pacer()
        if args.shadow_seconds:
            rollout.start()
            pacer.reset()
            while not rospy.is_shutdown() and rollout.state not in ('HELD', 'EXIT'):
                time.sleep(pacer.remaining())
                if pacer.due(True):
                    rollout.tick()
        else:
            with Keyboard() as keyboard:
                while not rospy.is_shutdown() and rollout.state != 'EXIT':
                    key = keyboard.read(pacer.remaining())
                    if key == 'i' and executor:
                        initialize_from_key(rollout, executor, keyboard)
                        # Setup is blocking, with its own keyboard cancellation;
                        # restart the inactive clock without a catch-up burst.
                        pacer.reset()
                    elif key is not None:
                        previous_state = rollout.state
                        rollout.key(key)
                        if previous_state == 'HELD' and rollout.state == 'QUERYING':
                            # s may synchronously inspect ROS services and capture
                            # the first observation. No control tick was due during
                            # that setup; start timing only after it completes.
                            # Never reset during an active query/chunk/alignment.
                            pacer.reset()
                    if pacer.due(rollout.state in ('QUERYING', 'RUNNING', 'ALIGNING', 'ENTERING')):
                        rollout.tick()
        return 0
    finally:
        # Stop arm delivery first, then interrupt RPC and release image subscribers/readers.
        try:
            if rollout:
                rollout.close()
        finally:
            try:
                if executor:
                    executor.close()
            finally:
                try:
                    if observations:
                        observations.close()
                finally:
                    try:
                        if states:
                            states.close()
                    finally:
                        capture_gc.collect_idle()
        if pacer and pacer.intervals:
            intervals = pacer.intervals
            event(dict(control_tick_count=len(intervals),
                       measured_tick_hz=len(intervals) / sum(intervals),
                       max_tick_interval_ms=max(intervals) * 1000,
                       simulated_or_executed_action_count=rollout.sent if rollout else 0,
                       physical_target_count=rollout.sent if rollout and executor else 0,
                       physical_target_count_scope='policy_actions_only_excludes_holds_alignment_both_entry_types_and_initializer',
                       first_frame_alignment_target_count=rollout.alignment_sent if rollout else 0,
                       post_alignment_entry_target_count=rollout.entry_sent if rollout else 0,
                       chunk_entry_transition_target_count=rollout.chunk_entry_sent if rollout else 0,
                       initialization_attempts=executor.initialization_attempts if executor else 0,
                       initialization_successes=executor.initialization_successes if executor else 0))


def cli():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    try:
        return main()
    except KeyboardInterrupt:
        event('Interrupted; original executor stop/hold cleanup requested.')
        return 130
    except Exception as exc:
        print(f'INFERENCE STOPPED: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(cli())
