import copy
import json
import socket
import threading

import numpy as np
import pytest

from lingbot_pillow_inference.model import ACTION_SPACE, CAMERAS, IMAGE_PREPROCESSING, NATIVE_SHAPE, PROMPT, observation
from lingbot_pillow_inference.server import compute_request, make_server
from lingbot_pillow_inference.training_client import reference_chunk
from lingbot_pillow_inference.wire import Client, ProtocolError, check_identity, receive_packet, send_packet


def identity():
    return dict(model_family="lingbot_v2", protocol="aloha_lingbot_v2_tcp.v1",
                checkpoint_sha256="a"*64, policy_sha256="b"*64, step=6000,
                camera_names=list(CAMERAS), native_shape=[480,640,3],
                model_image_shape=[256,256,3], action_shape=[50,14], fps=50,
                precision="bf16", rtc=False, base_action=False,
                action_space=ACTION_SPACE, adapt_to_pi=False, delta_joint_training=True,
                absolute_joint_output=True, normalization="training_meanstd",
                image_preprocessing=IMAGE_PREPROCESSING, source_live_deployment_ready=False,
                prompt=PROMPT)


class FakePolicy:
    def __init__(self):
        self.identity=identity()
        self.last=None

    def infer(self,state,frames,color,seed=None):
        self.last=(state.copy(),{k:v.copy() for k,v in frames.items()},color,seed)
        return {"actions":np.tile(np.arange(14,dtype=np.float32),(50,1)),"inference_ms":1.0}


@pytest.mark.parametrize("field,value",[("model_family","pi05"),("protocol","aloha_pi05_tcp.v1"),
    ("model_image_shape",[224,224,3]),("normalization","training_checkpoint_quantile"),
    ("absolute_joint_output",False),("precision","fp16"),("step",-1)])
def test_reject_wrong_model_contract(field,value):
    item=identity();item[field]=value
    with pytest.raises(ProtocolError):check_identity(item)


def test_pin_model_and_sampling_identity():
    check_identity(identity(),"a"*64,"b"*64)
    with pytest.raises(ProtocolError):check_identity(identity(),"c"*64,"b"*64)
    with pytest.raises(ProtocolError):check_identity(identity(),"a"*64,"d"*64)


def test_absolute_training_preserves_absolute_output_contract():
    item = identity()
    item['delta_joint_training'] = False
    check_identity(item)
    item['absolute_joint_output'] = False
    with pytest.raises(ProtocolError):
        check_identity(item)
    item['absolute_joint_output'] = True
    item['delta_joint_training'] = 'false'
    with pytest.raises(ProtocolError):
        check_identity(item)


def test_native_rgb_bgr_and_owned_buffers():
    frames={name:np.zeros(NATIVE_SHAPE,np.uint8) for name in CAMERAS}
    frames[CAMERAS[0]][:]=[3,9,200]
    out=observation(np.zeros(14),frames,"BGR")
    assert out["images"][CAMERAS[0]][0,0].tolist()==[200,9,3]
    frames[CAMERAS[0]][:]=0
    assert out["images"][CAMERAS[0]][0,0].tolist()==[200,9,3]


def test_reject_pi05_prepared_pixels():
    frames={name:np.zeros((224,224,3),np.uint8) for name in CAMERAS}
    with pytest.raises(ValueError):observation(np.zeros(14),frames,"RGB")
    with pytest.raises(ValueError):Client(image_transport="prepared")


def test_packet_roundtrip_fragmentation():
    first,second=socket.socketpair()
    try:
        meta={"schema":1,"request_id":"x","kind":"hello"}
        thread=threading.Thread(target=lambda:send_packet(first,meta,b"abc"));thread.start()
        decoded,payload=receive_packet(second)
        thread.join()
        assert decoded==meta and payload==b"abc"
    finally:first.close();second.close()


def test_recording_tail_mask_excludes_padded_targets():
    actions=np.arange(14*53,dtype=np.float32).reshape(53,14)
    chunk,valid=reference_chunk(actions,50)
    assert chunk.shape==(50,14) and valid.sum()==3
    np.testing.assert_array_equal(chunk[2:],np.repeat(actions[-1:],48,axis=0))


@pytest.mark.parametrize("transport",["native","native_zlib"])
def test_rpc_roundtrip_no_robot_commands(transport):
    policy=FakePolicy()
    server=make_server(("127.0.0.1",0),policy)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    client=Client("127.0.0.1",server.server_address[1],timeout=3,image_transport=transport)
    try:
        assert client.hello()["step"]==6000
        frames={name:np.full(NATIVE_SHAPE, i+1, np.uint8) for i,name in enumerate(CAMERAS)}
        state=np.arange(14,dtype=np.float32)
        result=client.predict(state,frames,source_color="RGB",seed=123)
        assert result["actions"].shape==(50,14)
        np.testing.assert_array_equal(policy.last[0],state)
        assert policy.last[2:]==("RGB",123)
        np.testing.assert_array_equal(policy.last[1][CAMERAS[2]],frames[CAMERAS[2]])
        policy.identity["policy_sha256"]="c"*64
        with pytest.raises(ProtocolError):client.hello()
    finally:
        client.close();server.shutdown();server.server_close();thread.join(timeout=3)


@pytest.mark.parametrize("change",[{"state":[float('nan')]*14},{"source_color":"unknown"},
                                  {"seed":True},{"image_transport":{}},{"kind":"move"}])
def test_malformed_requests_fail_closed(change):
    meta=dict(schema=1,request_id="x",kind="predict",state=[0.]*14,source_color="RGB")
    meta.update(change)
    with pytest.raises((ProtocolError,ValueError)):
        compute_request(FakePolicy(),meta,bytes(3*480*640*3))


def test_compressed_bundle_is_bounded_and_no_trailing_data():
    import zlib
    meta=dict(schema=1,request_id="x",kind="predict",state=[0.]*14,source_color="RGB",image_codec="zlib")
    for raw in (bytes(3*480*640*3-1),bytes(3*480*640*3+1)):
        with pytest.raises(ProtocolError):compute_request(FakePolicy(),meta,zlib.compress(raw))
    with pytest.raises(ProtocolError):
        compute_request(FakePolicy(),meta,zlib.compress(bytes(3*480*640*3))+b"extra")
    with pytest.raises(ProtocolError):compute_request(FakePolicy(),meta,b"not compressed")
