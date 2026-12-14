"""Read ROS feedback, then use the unchanged parallel camera-consumer snapshot."""
import threading
import time

import numpy as np

from .model import CAMERAS

JOINTS = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate')
FINGER_CLOSED = .01844
FINGER_SPAN = .05800 - FINGER_CLOSED
CACHE_CAMERAS = ('video_overhead', 'video_left', 'video_right')


def decode_state_pair(messages):
    """One complete JointState result per arm supplies both position and velocity."""
    positions, velocities = [], []
    for side in ('left', 'right'):
        msg = messages[side]
        if (len(msg.name) != len(set(msg.name)) or len(msg.position) != len(msg.name)
                or len(msg.velocity) != len(msg.name)):
            raise RuntimeError(f'{side}: malformed JointState or missing velocity')
        indices = {name: index for index, name in enumerate(msg.name)}
        try:
            selection = [indices[name] for name in JOINTS + ('left_finger',)]
        except KeyError as exc:
            raise RuntimeError(f'{side}: missing expected VX300S joint {exc}') from exc
        p = np.asarray(msg.position, dtype=np.float64)[selection].copy()
        v = np.asarray(msg.velocity, dtype=np.float64)[selection].copy()
        if not np.isfinite(p).all() or not np.isfinite(v).all():
            raise RuntimeError(f'{side}: invalid joint feedback')
        p[6] = (p[6] - FINGER_CLOSED) / FINGER_SPAN
        v[6] /= FINGER_SPAN
        positions.append(p)
        velocities.append(v)
    return np.concatenate(positions), np.concatenate(velocities)


class RosStates:
    def __init__(self, rospy, timeout=.1):
        from sensor_msgs.msg import JointState
        self.rospy, self.timeout = rospy, timeout
        self.lock, self.messages = threading.Lock(), {}
        self.subscribers = [rospy.Subscriber('/puppet_' + side + '/joint_states', JointState,
            lambda msg, side=side: self._receive(side, msg), queue_size=1, tcp_nodelay=True)
            for side in ('left', 'right')]

    def _receive(self, side, msg):
        with self.lock:
            self.messages[side] = time.monotonic(), msg

    def read(self):
        now = time.monotonic()
        with self.lock:
            results = dict(self.messages)
        messages = {}
        for side in ('left', 'right'):
            if side not in results or now - results[side][0] > self.timeout:
                raise RuntimeError(f'Missing/stale /puppet_{side}/joint_states')
            msg = results[side][1]
            stamp = msg.header.stamp.to_sec()
            age = self.rospy.get_time() - stamp
            if stamp <= 0 or not -.005 <= age <= self.timeout:
                raise RuntimeError(f'{side}: stale/invalid driver joint timestamp (age={age:.4f}s)')
            messages[side] = msg
        return decode_state_pair(messages)

    def wait_ready(self, timeout=5.):
        deadline = time.monotonic() + timeout
        while True:
            try:
                self.read()
                return
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.01)

    def close(self):
        for subscriber in self.subscribers:
            subscriber.unregister()


class StandardObservations:
    source_color = 'BGR'

    def __init__(self, states, mapping=None):
        self.mapping = mapping or dict(zip(CAMERAS, CACHE_CAMERAS))
        self.camera_names = tuple(self.mapping[name] for name in CAMERAS)
        from camera_utils.capture import acquire_camera_readers
        self.states = states
        try:
            self.lease = acquire_camera_readers(self.camera_names, timeout=5.)
        except Exception as exc:
            raise RuntimeError(
                'Standard camera sources are unavailable. Existing /usb_cam_*/image_raw is not '
                'an authenticated V4L2-monotonic shared source. This node does not replace those '
                'headers with receipt/FPS timestamps. See README.md, current hardware boundary. '
                f'Original error: {exc}') from exc

    def capture(self, include_images=False):
        from contracts.standard_capture import capture_observation
        self.lease.check_health()
        return capture_observation(self.states.read, self.camera_names, include_images=include_images)

    def model_frames(self, observation):
        return {model: observation.images[self.mapping[model]] for model in CAMERAS}

    def close(self):
        self.lease.close()
