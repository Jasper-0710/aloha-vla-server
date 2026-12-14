"""Exercise the actual shared HTTP server with a simulated LingBot backend."""
import base64
import json
import threading
import urllib.error
import urllib.request
import zlib

import numpy as np
import pytest

from aloha_vla_server.contracts import CAMERAS, IMAGE_SHAPE, SCHEMA, ProtocolError
from aloha_vla_server.http_server import make_server
from lingbot_pillow_inference.http_adapter import Policy
from lingbot_pillow_inference.http_client import Client
from lingbot_pillow_inference.model import PROMPT


class Core:
    def __init__(self):
        self.identity = dict(action_space='aloha_recorded_absolute_v1', action_shape=[50, 14],
                             fps=50, absolute_joint_output=True, policy_sha256='a' * 64, step=6000)
        self.calls = []
        self.bad_actions = False

    def infer(self, state, images, source_color, *, prompt):
        self.calls.append((state.copy(), {k: v.copy() for k, v in images.items()}, source_color, prompt))
        result = np.tile(state, (50, 1))
        if self.bad_actions:
            result[0, 0] = np.nan
        return {'actions': result}


@pytest.fixture
def live():
    core = Core()
    adapter = Policy(core)
    server = make_server(('127.0.0.1', 0), adapter.info, adapter.infer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f'http://127.0.0.1:{server.server_port}'
    yield core, adapter, endpoint
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def frames():
    return {name: np.full(IMAGE_SHAPE, [i + 11, i + 42, i + 199], np.uint8)
            for i, name in enumerate(CAMERAS)}


def body(adapter):
    pixels = base64.b64encode(zlib.compress(bytes(np.prod(IMAGE_SHAPE)))).decode('ascii')
    return dict(schema=SCHEMA, request_id='test-1', model_id=adapter.info.model_id,
                state=[0.] * 14, images={k: pixels for k in CAMERAS}, prompt=PROMPT)


def post(endpoint, value):
    request = urllib.request.Request(endpoint + '/v1/predict',
                                     data=json.dumps(value).encode(),
                                     headers={'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=3) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.load(exc)


def test_shared_http_roundtrip_preserves_axes_grippers_pixels_and_prompt(live):
    core, adapter, endpoint = live
    client = Client(endpoint)
    info = client.hello()
    assert info['schema'] == SCHEMA and info['action_shape'] == [50, 14]
    assert info['fps'] == 50 and info['prompt_required'] is True and info['step'] == 6000
    assert info['model_id'].startswith('lingbot-vla-v2:step-6000:')
    state = np.arange(14, dtype=np.float32) / 10
    state[[6, 13]] = [-.03, 1.09]  # Preserve recorded gripper labels, without clipping/scaling.
    images = frames()
    for prompt in (PROMPT, 'Use the right arm to place the block in the tray.'):
        result = client.predict(state, images, prompt=prompt)
        np.testing.assert_array_equal(result['actions'], np.tile(state, (50, 1)))
        np.testing.assert_array_equal(core.calls[-1][0], state)
        assert core.calls[-1][2:] == ('RGB', prompt)
        for name in CAMERAS:
            np.testing.assert_array_equal(core.calls[-1][1][name], images[name])
        assert result['inference_ms'] >= 0 and result['round_trip_ms'] >= 0
    assert client.hello()['model_id'] == info['model_id']


def test_model_identity_changes_with_weights_and_pins_client(live):
    core, adapter, endpoint = live
    assert Policy(core).info.model_id == adapter.info.model_id
    core.identity['policy_sha256'] = 'b' * 64
    assert Policy(core).info.model_id != adapter.info.model_id
    with pytest.raises(ProtocolError, match='expected-model'):
        Client(endpoint, expected_model='wrong').hello()
    request = body(adapter)
    request['model_id'] = 'wrong'
    status, _ = post(endpoint, request)
    assert status == 409 and not core.calls


@pytest.mark.parametrize('change', [
    {'schema': 'old-tcp'}, {'request_id': ''}, {'prompt': ''}, {'prompt': '界' * 1366},
    {'state': [0.] * 13}, {'state': [float('nan')] * 14},
    {'images': {}}, {'images': {k: 'not base64' for k in CAMERAS}},
])
def test_invalid_observation_rejected_before_model(live, change):
    core, adapter, endpoint = live
    request = body(adapter)
    request.update(change)
    assert post(endpoint, request)[0] == 400
    assert not core.calls


@pytest.mark.parametrize('pixels', [b'x', bytes(921601), bytes(921600) + b'extra'])
def test_decompression_length_and_trailing_stream_rejected(live, pixels):
    core, adapter, endpoint = live
    request = body(adapter)
    encoded = zlib.compress(pixels) if len(pixels) != 921605 else zlib.compress(pixels[:921600]) + b'extra'
    request['images'][CAMERAS[0]] = base64.b64encode(encoded).decode('ascii')
    assert post(endpoint, request)[0] == 400 and not core.calls


def test_backend_invalid_output_returns_500(live):
    core, adapter, endpoint = live
    core.bad_actions = True
    assert post(endpoint, body(adapter))[0] == 500


def test_prompt_does_not_mutate_model_default():
    # Test the real preprocessing boundary without loading GPU model parameters.
    from lingbot_pillow_inference.model import PillowPolicy
    from types import SimpleNamespace
    sample = object.__new__(PillowPolicy)
    sample.prompt = PROMPT
    sample.validate_prompt = lambda value: None
    sample.torch = SimpleNamespace(from_numpy=lambda value: value)
    sample.transform = SimpleNamespace(apply=lambda value, **kwargs: value)
    # An empty mapping cannot pass observation; use a tiny tensor stand-in for images.
    class Tensor:
        def permute(self, *args): return self
        def float(self): return self
        def __truediv__(self, value): return self
    sample.torch.from_numpy = lambda value: Tensor() if value.ndim == 3 else value
    sample.resize = lambda value: value
    result = sample.prepare(np.zeros(14), frames(), 'RGB', prompt='a different task')
    assert result['task'] == 'a different task'
    assert sample.prompt == PROMPT


def test_official_factory_entrypoint_honors_device_and_options(monkeypatch):
    import sys
    from types import SimpleNamespace
    import lingbot_pillow_inference.model as model
    from lingbot_pillow_inference.http_adapter import load_policy
    captured = {}
    def create(checkpoint, **kwargs):
        captured.update(checkpoint=checkpoint, **kwargs)
        return Core()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setattr(model, 'PillowPolicy', create)
    monkeypatch.setenv('LINGBOT_COMPILE', '0')
    monkeypatch.setenv('LINGBOT_NUM_STEPS', '7')
    policy = load_policy(checkpoint=__import__('pathlib').Path('/test/checkpoint'), device='cuda:2')
    assert policy.info.step == 6000
    assert captured['device'] == 'cuda:2' and captured['num_steps'] == 7
    assert captured['compile_model'] is False


def test_warmup_uses_the_same_unseeded_path_as_http(capsys):
    core = Core()
    calls = []
    core.smoke = lambda count, **kwargs: calls.append((count, kwargs)) or {'ok': True}
    Policy(core).warmup()
    assert calls == [(3, {'seed': None})]
