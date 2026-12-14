import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from lingbot_pillow_inference import node
from lingbot_pillow_inference.model import CAMERAS
from lingbot_pillow_inference.ros_camera import (ROS_CAPTURE_KIND, ROS_TOPICS, RosCameras,
    RosObservations, decode_image, validate_ros_capture_payload)
from lingbot_pillow_inference.server import compute_request
from lingbot_pillow_inference.wire import IMAGE_BYTES, ProtocolError


def image(encoding='rgb8', padding=0, pixel=None):
    channels = {'rgb8':3, 'bgr8':3, 'rgba8':4, 'bgra8':4, 'mono8':1}[encoding]
    rows = np.zeros((480, 640*channels+padding), np.uint8)
    values = pixel or {'rgb8':[230,40,10], 'bgr8':[10,40,230], 'rgba8':[230,40,10,1],
                      'bgra8':[10,40,230,1], 'mono8':[40]}[encoding]
    rows[:, :640*channels].reshape(480,640,channels)[:] = values
    return SimpleNamespace(height=480,width=640,step=rows.shape[1],encoding=encoding,
        data=rows.tobytes(),header=SimpleNamespace(stamp=SimpleNamespace(to_sec=time.time),
                                                 seq=17,frame_id='camera'))


class FakeRos:
    def __init__(self, messages):
        self.messages = messages
        self.subscribers = []
    def Subscriber(self, topic, message_type, callback, **kwargs):
        sub = SimpleNamespace(topic=topic, callback=callback, closed=False, options=kwargs)
        def close():
            sub.closed = True
        sub.unregister = close
        self.subscribers.append(sub)
        if topic in self.messages:
            callback(self.messages[topic])
        return sub
    get_time = staticmethod(time.time)
    is_shutdown = staticmethod(lambda: False)


@pytest.fixture
def ros(monkeypatch):
    monkeypatch.setitem(sys.modules, 'sensor_msgs', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'sensor_msgs.msg', SimpleNamespace(Image=object))
    return FakeRos({topic:image() for topic in ROS_TOPICS.values()})


@pytest.mark.parametrize('encoding', ['rgb8','bgr8','rgba8','bgra8','mono8'])
def test_color_and_padded_rows_match_recorders_rgb_conversion(encoding):
    pixels = decode_image(image(encoding,padding=19))
    assert pixels.shape == (480,640,3) and pixels.dtype == np.uint8
    np.testing.assert_array_equal(pixels[123,456], [40]*3 if encoding == 'mono8' else [230,40,10])
    assert not pixels.flags.writeable


def test_truncated_buffer_and_wrong_native_shape_rejected():
    msg = image()
    msg.data = msg.data[:-1]
    with pytest.raises(RuntimeError,match='Incomplete'):
        decode_image(msg)
    msg = image()
    msg.width = 320
    with pytest.raises(RuntimeError,match='native'):
        decode_image(msg)


def test_state_read_then_latest_owned_images_and_distinct_provenance(ros):
    reads = []
    state = np.arange(14,dtype=float)
    def read():
        reads.append(1)
        return state,state+1
    obs = RosObservations(SimpleNamespace(rospy=ros,read=read))
    try:
        first = obs.capture(include_images=True)
        assert len(reads) == 1
        assert first.images.keys() == set(CAMERAS)
        assert obs.source_color == 'RGB'
        payload = first.recording_fields()
        assert payload['capture_kind'] == ROS_CAPTURE_KIND
        assert 'capture_contract_version' not in payload
        assert payload['camera_observation']['timestamp_provenance'] == 'ros_header_wall_clock'
        state[:] = 99
        np.testing.assert_array_equal(first.qpos,np.arange(14))
        obs.cameras._receive('cam_high',image(pixel=[1,2,3]))
        np.testing.assert_array_equal(first.images['cam_high'][0,0],[230,40,10])
        second = obs.capture(include_images=True)
        np.testing.assert_array_equal(second.images['cam_high'][0,0],[1,2,3])
        assert len(reads) == 2
    finally:
        obs.close()
    assert all(sub.closed for sub in ros.subscribers)
    assert all(sub.options['queue_size'] == 1 for sub in ros.subscribers)


@pytest.mark.parametrize('fault',['header_stale','header_future','receipt_stale','skew','missing','malformed'])
def test_camera_failures_reject_capture(ros,fault):
    cameras=RosCameras(ros)
    try:
        if fault == 'missing':
            del cameras.frames['cam_left_wrist']
        elif fault == 'malformed':
            msg=image();msg.data=b''
            cameras._receive('cam_left_wrist',msg)
        elif fault == 'receipt_stale':
            cameras.frames['cam_left_wrist'][1]['received_monotonic'] -= 1
        else:
            wall=time.time()
            for _,meta in cameras.frames.values():
                meta['header_stamp_ros'] = wall-.01
            cameras.frames['cam_left_wrist'][1]['header_stamp_ros'] = {
                'header_stale': wall-1,'header_future':wall+1,'skew':wall-.16}[fault]
        with pytest.raises(RuntimeError):
            cameras.check()
    finally:
        cameras.close()


def test_snapshot_metadata_includes_original_ros_header_without_clock_relabel(ros):
    cameras=RosCameras(ros)
    try:
        report=cameras.check()
        meta=report['cameras']['cam_high']
        assert meta['header_seq'] == 17 and meta['header_frame_id'] == 'camera'
        assert meta['header_stamp_ros'] > 1_000_000_000
        assert 'driver_timestamp' not in meta
    finally:
        cameras.close()


def test_server_uses_ros_validation_and_rgb_pixels_and_rejects_mixed_state(ros):
    observations=RosObservations(SimpleNamespace(rospy=ros,read=lambda:(np.zeros(14),np.ones(14))))
    try:
        obs=observations.capture(True)
        capture=obs.recording_fields()
        capture['qpos']=capture['qpos'].tolist();capture['qvel']=capture['qvel'].tolist()
        received=[]
        def infer(state,frames,color,seed=None):
            received.append((state,frames,color))
            return dict(actions=np.zeros((50,14)),inference_ms=1.)
        policy=SimpleNamespace(identity={},infer=infer)
        request=dict(kind='predict',request_id='test',source_color='RGB',state=obs.qpos.tolist(),capture_fields=capture)
        pixels=b''.join(obs.images[name].tobytes() for name in CAMERAS)
        assert len(pixels) == IMAGE_BYTES
        reply=compute_request(policy,request,pixels)
        assert reply['identity']['supported_capture_kinds'][-1] == ROS_CAPTURE_KIND
        assert received[0][2] == 'RGB'
        np.testing.assert_array_equal(received[0][1]['cam_right_wrist'][0,0],[230,40,10])
        request['state']=[1.]*14
        with pytest.raises(ProtocolError,match='different captured observation'):
            compute_request(policy,request,pixels)
        request['state']=obs.qpos.tolist()
        request['source_color']='BGR'
        with pytest.raises(ProtocolError,match='RGB'):
            compute_request(policy,request,pixels)
        request['source_color']='RGB'
        request['capture_fields']['capture_kind']='unsupported'
        with pytest.raises(ProtocolError,match='Unsupported observation source'):
            compute_request(policy,request,pixels)
        assert len(received) == 1
    finally:
        observations.close()


def test_ros_header_payload_cannot_impersonate_standard_contract(ros):
    observations=RosObservations(SimpleNamespace(rospy=ros,read=lambda:(np.zeros(14),np.ones(14))))
    try:
        payload=observations.capture().recording_fields()
        payload['camera_observation']['timestamp_provenance']='v4l2_monotonic'
        with pytest.raises(RuntimeError,match='provenance'):
            validate_ros_capture_payload(payload)
    finally:
        observations.close()


def test_camera_only_node_never_reads_arms_or_connects_to_server(monkeypatch):
    calls=[]
    node.flash_root()
    from contracts import capture_gc
    monkeypatch.setattr(capture_gc,'collect_idle',lambda:None)
    rospy=SimpleNamespace(init_node=lambda *a,**k:calls.append('init'),get_param=lambda *a,**k:False)
    monkeypatch.setitem(sys.modules,'rospy',rospy)
    monkeypatch.setattr(node,'Client',lambda *a,**k:pytest.fail('camera check contacted GPU'))
    monkeypatch.setattr(node,'RosStates',lambda *a,**k:pytest.fail('camera check read arm states'))
    monkeypatch.setattr(node,'ExistingExecutor',lambda *a,**k:pytest.fail('camera check constructed executor'))
    class Cameras:
        def __init__(self,*a):
            calls.append('cameras')
        def wait_ready(self):
            return {}
        def close(self):
            calls.append('close')
    monkeypatch.setattr(node,'RosCameras',Cameras)
    monkeypatch.setattr(node,'event',lambda *a:None)
    assert node.main(['--check-cameras']) == 0
    assert calls == ['init','cameras','close']


