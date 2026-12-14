"""Latest ROS Image observations matching the legacy HF recorder's input path.

ROS publication headers and local receipt clocks remain distinct. This adapter
never labels either clock as an exposure/V4L2 timestamp or standard_capture.
"""
from dataclasses import dataclass
import math
import threading
import time

import numpy as np

from .model import CAMERAS

ROS_CAPTURE_KIND = 'aloha_hf_ros_latest.v1'
ROS_TOPICS = {name: f'/usb_{name}/image_raw' for name in CAMERAS}
MAX_FRAME_AGE = .2
MAX_CAMERA_SKEW = .1
FUTURE_MARGIN = .005


def decode_image(message):
    """Decode the recorder's supported encodings, including padded ROS rows."""
    import cv2
    formats = {'rgb8': (3, None), 'bgr8': (3, cv2.COLOR_BGR2RGB),
               'rgba8': (4, cv2.COLOR_RGBA2RGB), 'bgra8': (4, cv2.COLOR_BGRA2RGB),
               'mono8': (1, cv2.COLOR_GRAY2RGB)}
    if message.encoding not in formats:
        raise RuntimeError(f'Unsupported ROS image encoding: {message.encoding}')
    channels, conversion = formats[message.encoding]
    if (message.height, message.width) != (480, 640):
        raise RuntimeError(f'Expected native 480x640 image, got {message.height}x{message.width}')
    if message.step < message.width * channels or len(message.data) != message.step * message.height:
        raise RuntimeError('Incomplete ROS image buffer or invalid row stride')
    rows = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    pixels = rows[:, :message.width * channels].reshape(message.height, message.width, channels)
    if conversion is None:
        pixels = pixels.copy()
    else:
        pixels = cv2.cvtColor(pixels[:, :, 0] if channels == 1 else pixels, conversion)
    pixels.setflags(write=False)
    return pixels


def _finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def validate_ros_capture_payload(payload):
    """Validate only the declared ROS clocks, using values from the robot host."""
    if not isinstance(payload, dict) or payload.get('capture_kind') != ROS_CAPTURE_KIND:
        raise RuntimeError('Unknown ROS observation format')
    for name in ('qpos', 'qvel'):
        values = np.asarray(payload.get(name), dtype=np.float64)
        if values.shape != (14,) or not np.isfinite(values).all():
            raise RuntimeError(f'Invalid ROS observation {name}')
    keys = ('robot_read_started_at', 'timestamp', 'camera_snapshot_at', 'ros_snapshot_at')
    if not all(_finite(payload.get(key)) and payload[key] > 0 for key in keys):
        raise RuntimeError('Invalid ROS observation clock values')
    if not payload['robot_read_started_at'] <= payload['timestamp'] <= payload['camera_snapshot_at']:
        raise RuntimeError('ROS cameras must be snapshotted after the state read')
    if payload['camera_snapshot_at'] - payload['robot_read_started_at'] > MAX_FRAME_AGE:
        raise RuntimeError('ROS observation capture took too long')
    observation = payload.get('camera_observation', {})
    if (observation.get('timestamp_provenance') != 'ros_header_wall_clock'
            or observation.get('pairing') != 'latest_after_joint_state'):
        raise RuntimeError('ROS observation has incorrect clock provenance or pairing')
    cameras = observation.get('cameras', {})
    if set(cameras) != set(CAMERAS):
        raise RuntimeError('Incomplete ROS camera snapshot')
    stamps, topics = [], []
    for name in CAMERAS:
        camera = cameras[name]
        stamp, received = camera.get('header_stamp_ros'), camera.get('received_monotonic')
        if not _finite(stamp) or stamp <= 0 or not _finite(received) or received <= 0:
            raise RuntimeError(f'{name}: invalid ROS camera timestamp')
        if not -FUTURE_MARGIN <= payload['ros_snapshot_at'] - stamp <= MAX_FRAME_AGE:
            raise RuntimeError(f'{name}: stale/future ROS image header')
        if not 0 <= payload['camera_snapshot_at'] - received <= MAX_FRAME_AGE:
            raise RuntimeError(f'{name}: stale/future ROS image receipt')
        if (camera.get('shape') != [480, 640, 3]
                or camera.get('source_encoding') not in ('rgb8', 'bgr8', 'rgba8', 'bgra8', 'mono8')
                or not isinstance(camera.get('header_seq'), int)
                or not isinstance(camera.get('header_frame_id'), str)):
            raise RuntimeError(f'{name}: invalid ROS image description')
        topic = camera.get('topic')
        if not isinstance(topic, str) or not topic.startswith('/') or topic == '/':
            raise RuntimeError(f'{name}: invalid ROS image topic')
        stamps.append(stamp)
        topics.append(topic)
    if len(set(topics)) != 3:
        raise RuntimeError('Three distinct ROS image topics are required')
    if max(stamps) - min(stamps) > MAX_CAMERA_SKEW:
        raise RuntimeError('ROS camera header skew exceeds 100 ms')


class RosCameras:
    source_color = 'RGB'

    def __init__(self, rospy, topics=None):
        from sensor_msgs.msg import Image
        self.rospy = rospy
        self.topics = dict(ROS_TOPICS if topics is None else topics)
        if (set(self.topics) != set(CAMERAS) or len(set(self.topics.values())) != 3
                or any(not isinstance(t, str) or not t.startswith('/') for t in self.topics.values())):
            raise ValueError('Declare three distinct absolute ROS image topics')
        self.lock = threading.Lock()
        self.frames, self.errors, self.subscribers = {}, {}, []
        try:
            for name in CAMERAS:
                self.subscribers.append(rospy.Subscriber(self.topics[name], Image,
                    lambda msg, name=name: self._receive(name, msg), queue_size=1,
                    buff_size=4 * 1024 * 1024, tcp_nodelay=True))
        except BaseException:
            self.close()
            raise

    def _receive(self, name, message):
        received = time.monotonic()
        try:
            pixels = decode_image(message)
            metadata = dict(topic=self.topics[name], source_encoding=message.encoding,
                shape=list(pixels.shape), header_stamp_ros=message.header.stamp.to_sec(),
                header_seq=int(message.header.seq), header_frame_id=str(message.header.frame_id),
                received_monotonic=received)
            with self.lock:
                self.frames[name] = pixels, metadata
                self.errors.pop(name, None)
        except Exception as exc:
            with self.lock:
                self.errors[name] = str(exc)

    def snapshot(self, include_images=False):
        with self.lock:
            if self.errors:
                raise RuntimeError(f'Invalid ROS camera frames: {self.errors}')
            missing = [name for name in CAMERAS if name not in self.frames]
            if missing:
                raise RuntimeError(f'Missing ROS image topics: {[self.topics[n] for n in missing]}')
            frames = dict(self.frames)
            snapshot_at, ros_now = time.monotonic(), self.rospy.get_time()
        # Each callback owns immutable pixels. Later callbacks replace the entry;
        # they never mutate a frame already handed to the prediction worker.
        images = {name: frame[0] for name, frame in frames.items()} if include_images else {}
        observation = dict(timestamp_provenance='ros_header_wall_clock',
                           pairing='latest_after_joint_state',
                           cameras={name: dict(frame[1]) for name, frame in frames.items()})
        return images, observation, snapshot_at, ros_now

    def check(self):
        started = time.monotonic()
        _, cameras, finished, ros_now = self.snapshot()
        payload = dict(capture_kind=ROS_CAPTURE_KIND, qpos=np.zeros(14), qvel=np.zeros(14),
            robot_read_started_at=started, timestamp=started, camera_snapshot_at=finished,
            ros_snapshot_at=ros_now, camera_observation=cameras)
        validate_ros_capture_payload(payload)
        return dict(camera_source='ros', source_color=self.source_color,
                    camera_snapshot_at=finished, ros_snapshot_at=ros_now, **cameras)

    def wait_ready(self, timeout=5.):
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.check()
            except RuntimeError:
                if self.rospy.is_shutdown() or time.monotonic() >= deadline:
                    raise
                time.sleep(.01)

    def close(self):
        for subscriber in self.subscribers:
            subscriber.unregister()
        self.subscribers.clear()


@dataclass(frozen=True)
class RosObservation:
    qpos: np.ndarray
    qvel: np.ndarray
    images: dict
    robot_read_started_at: float
    robot_timestamp: float
    camera_snapshot_at: float
    ros_snapshot_at: float
    camera_observation: dict

    def recording_fields(self):
        return dict(capture_kind=ROS_CAPTURE_KIND, qpos=self.qpos, qvel=self.qvel,
            robot_read_started_at=self.robot_read_started_at, timestamp=self.robot_timestamp,
            camera_snapshot_at=self.camera_snapshot_at, ros_snapshot_at=self.ros_snapshot_at,
            camera_observation=self.camera_observation)


class RosObservations:
    source_color = 'RGB'

    def __init__(self, states, topics=None):
        self.states = states
        self.cameras = RosCameras(states.rospy, topics)
        try:
            self.cameras.wait_ready()
        except BaseException:
            self.cameras.close()
            raise

    def capture(self, include_images=False):
        started = time.monotonic()
        qpos, qvel = (np.asarray(v, dtype=np.float64).copy() for v in self.states.read())
        finished = time.monotonic()
        images, cameras, snapshot_at, ros_now = self.cameras.snapshot(include_images)
        observation = RosObservation(qpos, qvel, images, started, finished, snapshot_at, ros_now, cameras)
        validate_ros_capture_payload(observation.recording_fields())
        return observation

    def model_frames(self, observation):
        return observation.images

    def close(self):
        self.cameras.close()
