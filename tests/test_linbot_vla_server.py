"""Pickup/place bridge regressions without CUDA, ROS, weights or video files."""
import base64
from contextlib import contextmanager
import json
from io import BytesIO
import threading
from types import SimpleNamespace
import zlib

import numpy as np
from PIL import Image, ImageDraw
import pytest

from aloha_vla_server.contracts import ACTION_SPACE, CAMERAS, IMAGE_SHAPE, ProtocolError
from aloha_vla_server.http_server import RequestError
from lingbot_pillow_inference.http_client import Client
from lingbot_pillow_inference.model import observation
from linbot_vla_server.model import GuidedPolicy, PickupCore, PickupPolicy, guided_assets, pickup_assets
from linbot_vla_server.scene import HintLayout, PICKUP_PROMPT, PLACE_PROMPT, Scene, check_box, check_point, training_jpeg
from linbot_vla_server.server import make_server

BOX = [408, 159, 468, 213]


def rgb(value):
    return np.full(IMAGE_SHAPE, value, np.uint8)


def frames():
    return dict(zip(CAMERAS, [rgb([22, 65, 91]), rgb([81, 0, 2]), rgb([0, 99, 58])]))


def select(scene):
    scene.update(rgb(15))
    scene.freeze(scene.revision)
    return scene.confirm(scene.revision, BOX)


@pytest.mark.parametrize('box', [[1, 1, 1, 2], [0, 0, 640, 8], [-1, 5, 8, 35], [2, 3, 50, 480],
                                 [True, 0, 12, 5], [2, 5, 3], [2, '3', 4, 5], None])
def test_bad_box(box):
    with pytest.raises(ValueError):
        check_box(box)


@pytest.mark.parametrize('point', [None, BOX, [5], [-1, 10], [640, 1], [2, 480], [0, True], [2.5, 9], ['4', 5]])
def test_bad_place_point(point):
    with pytest.raises(ValueError, match='point_xy'):
        check_point(point)


def export_point(rgb_frame, point):
    image = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(image)
    x, y = point
    draw.ellipse((x-8, y-8, x+8, y+8), fill=(0, 100, 255), outline='white', width=2)
    draw.line((x-15, y, x+15, y), fill=(0, 100, 255), width=2)
    draw.line((x, y-15, x, y+15), fill=(0, 100, 255), width=2)
    return np.asarray(image)


@pytest.mark.parametrize('layout', list(HintLayout))
@pytest.mark.parametrize('timing', ['persistent', 'first_frame'])
def test_placement_pixels_and_frame_timing(layout, timing):
    scene = Scene(mode='place', hint_layout=layout, release_point_mode=timing)
    for point in ([0, 0], [639, 479], [546, 209]):
        reference, live = rgb(14), rgb([100, 25, 60])
        scene.update(reference)
        scene.freeze(scene.revision)
        scene.confirm(scene.revision, point)
        for index, visibility in [(0, 'auto'), (15, 'auto'), (15, 'on'), (0, 'off')]:
            scene.set_hint_mode(scene.revision, visibility)
            trace = {}
            head, prompt = scene.panel(scene.revision, live, index, for_model=True, trace=trace)
            assert prompt == 'Place the object held in the gripper at the blue marked point.'
            assert trace == dict(point_xy=tuple(point), point_mode=visibility, frame_index=index)
            draw_live = visibility == 'on' or (visibility == 'auto' and (index == 0 or timing == 'persistent'))
            expected = export_point(live, point) if draw_live else live
            if layout is HintLayout.REFERENCE_PANEL:
                left = reference if visibility == 'off' else export_point(reference, point)
                expected = np.concatenate([left, expected], axis=1)
            if draw_live or layout is HintLayout.REFERENCE_PANEL:
                expected = training_jpeg(expected)
            np.testing.assert_array_equal(head, expected)
        np.testing.assert_array_equal(live, rgb([100, 25, 60]))
        assert scene.reset(scene.revision)['point_mode'] == 'auto'


def test_freeze_uses_displayed_frame_and_never_aliases_live_pixels():
    scene = Scene()
    source = rgb(18)
    scene.update(source)
    frame_id, _ = scene.view()
    source[:] = 43
    scene.update(source)
    scene.freeze(scene.revision, frame_id)
    revision = scene.revision
    scene.confirm(revision, BOX)
    with pytest.raises(RequestError):
        scene.reset(revision)
    for index in (0, 1, 183, 366):
        panel, prompt = scene.panel(scene.revision, frame_index=index)
        assert prompt == PICKUP_PROMPT
        assert panel.shape == (480, 1280, 3)
        assert panel[0, 0, 0] == 18 and panel[0, 640, 0] == 43
        np.testing.assert_array_equal(panel[159, 408:469], np.tile([255, 0, 0], (61, 1)))
        assert panel[163, 412, 0] == 18
        assert panel[159, 640 + 408, 0] == (255 if index == 0 else 43)
        panel[:] = 0
    np.testing.assert_array_equal(source, rgb(43))
    assert scene.status()['predictions'] == 0
    scene.reset(scene.revision)
    with pytest.raises(RequestError) as exc:
        scene.panel(scene.revision)
    assert exc.value.status == 428


@pytest.mark.parametrize('layout', list(HintLayout))
@pytest.mark.parametrize('mode, frame_index, draw_live, draw_reference', [
    ('auto', 0, True, True), ('auto', 17, False, True),
    ('off', 0, False, False), ('on', 17, True, True),
])
def test_model_pixels_before_resize_and_preserve_wrists(monkeypatch, layout, mode, frame_index,
                                                        draw_live, draw_reference):
    scene = Scene(hint_layout=layout)
    select(scene)
    scene.set_box_mode(scene.revision, mode)
    images = frames()
    live = np.random.default_rng(42).integers(256, size=IMAGE_SHAPE, dtype=np.uint8)
    head, _ = scene.panel(scene.revision, live, frame_index, for_model=True)
    images['cam_high'] = head
    expected = Image.fromarray(live)
    if draw_live:
        ImageDraw.Draw(expected).rectangle(BOX, outline='red', width=4)
    if layout is HintLayout.REFERENCE_PANEL:
        with pytest.raises(ValueError):
            observation(np.zeros(14), images, 'RGB')  # Only internal pickup inputs can be wide.
        canvas = Image.new('RGB', (1280, 480))
        left = Image.fromarray(rgb(15))
        if draw_reference:
            ImageDraw.Draw(left).rectangle(BOX, outline='red', width=4)
        canvas.paste(left)
        canvas.paste(expected, (640, 0))
        expected = canvas
    if layout is HintLayout.REFERENCE_PANEL or draw_live:
        encoded = BytesIO()
        expected.save(encoded, 'JPEG', quality=95, subsampling=0)
        encoded.seek(0)
        expected = Image.open(encoded)
    np.testing.assert_array_equal(head, np.asarray(expected))

    class Tensor:
        def __init__(self, x): self.x = x
        def permute(self, *axes): return Tensor(self.x.transpose(axes))
        def float(self): return Tensor(self.x.astype(np.float32))
        def __truediv__(self, n): return self.x / n

    from lingbot_pillow_inference.model import PillowPolicy
    monkeypatch.setattr(PillowPolicy, '__init__', lambda self, checkpoint: None)
    core = PickupCore(None, hint_layout=layout)
    assert core.main_shape == head.shape
    core.torch = SimpleNamespace(from_numpy=Tensor)
    core.validate_prompt = lambda prompt: None
    core.transform = SimpleNamespace(apply=lambda raw, policy_eval: raw)
    core.resize = lambda chw: chw
    raw = core.prepare(np.zeros(14), images, 'RGB', prompt='test')
    assert raw['task'] == 'test'
    for name in CAMERAS:
        pixel = np.asarray(expected) if name == 'cam_high' else images[name]
        np.testing.assert_array_equal(raw['observation.images.' + name], pixel.transpose(2, 0, 1).astype('f') / 255)


class Core:
    identity = dict(action_space=ACTION_SPACE, action_shape=[50, 14], fps=50, absolute_joint_output=True,
                    delta_joint_training=False, policy_sha256='a'*64, step=10)

    def __init__(self, actions=None):
        self.actions = actions
        self.calls = []
        self.hook = lambda: None

    def infer(self, state, images, color, *, prompt):
        self.calls.append((state, images, color, prompt))
        self.hook()
        return {'actions': self.actions if self.actions is not None else np.tile(state, (50, 1))}


@contextmanager
def serving(scene, **source):
    with make_server(('127.0.0.1', 0), scene, **source) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        client = Client(f'http://127.0.0.1:{server.server_port}')
        try:
            yield client
        finally:
            client.close()
            server.shutdown()
            thread.join(timeout=2)


@pytest.fixture(params=list(HintLayout))
def live(request):
    core = Core()
    scene = Scene(hint_layout=request.param)
    with serving(scene, policy=PickupPolicy(core, scene)) as client:
        yield client, core, scene


def test_video_demo_has_no_action_trace():
    scene = Scene()
    with serving(scene, demo=SimpleNamespace(count=10, first=0)) as client:
        with pytest.raises(ProtocolError, match='503'):
            client.request('/v1/action-trace?revision=' + scene.revision)


@pytest.mark.parametrize('layout', list(HintLayout))
def test_place_http_point_and_predictions(layout):
    scene = Scene(mode='place', hint_layout=layout)
    raw = np.ones((50, 14), dtype=np.float32)
    raw[0] = 0
    core = Core(raw)
    policy = GuidedPolicy(core, scene)
    with serving(scene, policy=policy) as client:
        def post(path='', **fields):
            return client.request('/v1/target' + path, json.dumps(dict(revision=scene.revision, **fields)).encode())
        info = client.hello()
        assert info['mode'] == 'place' and info['hint_layout'] == layout.value
        assert info['model_id'].startswith('linbot-place:') and info['release_point_mode'] == 'persistent'
        assert client.request('/v1/target')['prompt'] == PLACE_PROMPT
        with pytest.raises(ProtocolError, match='428'):
            client.predict(np.zeros(14), frames(), prompt='')
        post('/freeze')
        for invalid in [dict(bbox_xyxy=BOX), dict(point_xy=[-1, 5]), dict(bbox_xyxy=BOX, point_xy=[4, 5])]:
            with pytest.raises(ProtocolError, match='400'):
                post(**invalid)
        ready = post(point_xy=[102, 200])
        assert ready['point_xy'] == [102, 200] and 'bbox_xyxy' not in ready
        for i, visibility in enumerate(('auto', 'auto', 'off', 'on')):
            if i >= 2:
                assert post('/point-mode', point_mode=visibility)['revision'] == ready['revision']
            images = frames()
            images['cam_high'] = rgb(50 + i)
            with client.opener.open(client.endpoint + '/v1/reference.png?revision=' + scene.revision) as response:
                np.testing.assert_array_equal(np.asarray(Image.open(response))[200, 102], [0, 100, 255])
            reply = client.predict(np.zeros(14), images, prompt='')
            _, views, color, prompt = core.calls[-1]
            assert color == 'RGB' and prompt == PLACE_PROMPT
            for name in CAMERAS[1:]:
                np.testing.assert_array_equal(views[name], images[name])
            live = images['cam_high']
            ref = frames()['cam_high']
            if visibility != 'off':
                live, ref = (export_point(im, [102, 200]) for im in (live, ref))
            if layout is HintLayout.REFERENCE_PANEL:
                live = np.concatenate([ref, live], axis=1)
            if layout is HintLayout.REFERENCE_PANEL or visibility != 'off':
                live = training_jpeg(live)
            np.testing.assert_array_equal(views['cam_high'], live)
            np.testing.assert_array_equal(reply['actions'][1], ([.5] * 6 + [1]) * 2)
        trace = client.request('/v1/action-trace?revision=' + scene.revision)
        assert trace['chunk'] == 4 and trace['raw'] == raw.tolist()
        np.testing.assert_array_equal(trace['filtered'], reply['actions'])
        assert post('/reset')['point_xy'] is None


def test_existing_client_handshake_and_target_lifecycle(live):
    client, core, scene = live
    state = np.arange(14, dtype='f') / 10
    images = frames()
    info = client.hello()
    assert info['action_shape'] == [50, 14] and info['image_shape'] == list(IMAGE_SHAPE)
    assert info['prompt_required'] is False
    assert info['action_lowpass_alpha'] == 0.5
    assert info['arm_seed'] == 'first' and info['gripper_median3'] is False
    with pytest.raises(ProtocolError, match='428'):
        client.predict(state, images, prompt='')
    assert not core.calls
    status = client.request('/v1/target')
    assert status['stage'] == 'live' and status['hint_layout'] == info['hint_layout'] == scene.hint_layout.value
    def post(path, **values):
        return client.request(path, json.dumps(values).encode())
    with client.opener.open(client.endpoint + '/v1/frame.png') as response:
        frame_id = response.headers['X-Frame-Id']
        np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(response.read()))), images['cam_high'])
    post('/v1/preview', cam_high=base64.b64encode(zlib.compress(rgb(8).tobytes())).decode())
    frozen = post('/v1/target/freeze', revision=status['revision'], frame_id=frame_id)
    with pytest.raises(ProtocolError, match='400'):
        post('/v1/target', revision=frozen['revision'], bbox_xyxy=[-1, 0, 40, 2])
    ready = post('/v1/target', revision=frozen['revision'], bbox_xyxy=BOX, prompt='抓起红框内的物体。')
    assert ready['stage'] == 'ready' and client.hello() == info
    with client.opener.open(client.endpoint + '/v1/panel.png?revision=' + ready['revision']) as response:
        head = np.asarray(Image.open(BytesIO(response.read())))
        assert head.shape == scene.hint_layout.main_shape
        np.testing.assert_array_equal(head[BOX[1], BOX[0]], [255, 0, 0])
    assert scene.predictions == 0
    images['cam_high'] = rgb(100)
    for index, text in enumerate(('', 'Pick it up.')):
        reply = client.predict(state, images, prompt=text)
        np.testing.assert_array_equal(reply['actions'], np.tile(state, (50, 1)))
        q, views, color, prompt = core.calls[-1]
        np.testing.assert_array_equal(q, state)
        assert color == 'RGB' and prompt == (text or '抓起红框内的物体。')
        for wrist in CAMERAS[1:]:
            np.testing.assert_array_equal(views[wrist], images[wrist])
        expected = Image.fromarray(images['cam_high'])
        if index == 0:
            ImageDraw.Draw(expected).rectangle(BOX, outline='red', width=4)
        if scene.hint_layout is HintLayout.REFERENCE_PANEL:
            reference = Image.fromarray(frames()['cam_high'])
            ImageDraw.Draw(reference).rectangle(BOX, outline='red', width=4)
            pixels = training_jpeg(np.concatenate((reference, expected), axis=1))
        else:
            pixels = training_jpeg(np.asarray(expected)) if index == 0 else images['cam_high']
        np.testing.assert_array_equal(views['cam_high'], pixels)
    assert scene.status()['predictions'] == 2
    post('/v1/target/reset', revision=ready['revision'])
    with pytest.raises(ProtocolError, match='428'):
        client.predict(state, images, prompt='')
    assert len(core.calls) == 2


def test_operator_can_hide_first_box_and_toggle_between_predictions(live):
    client, core, scene = live
    def mode(revision, value):
        return client.request('/v1/target/box-mode', json.dumps(dict(revision=revision, box_mode=value)).encode())

    def image(route, revision):
        with client.opener.open(f'{client.endpoint}/v1/{route}.png?revision={revision}') as response:
            return np.asarray(Image.open(BytesIO(response.read())))

    assert client.request('/v1/target')['box_mode'] == 'auto'
    with pytest.raises(ProtocolError, match='428'):
        mode(scene.revision, 'on')
    scene.update(rgb(15))
    frozen = scene.freeze(scene.revision)['revision']
    assert mode(frozen, 'off')['stage'] == 'frozen'
    revision = scene.confirm(frozen, BOX)['revision']
    with pytest.raises(ProtocolError, match='409'):
        mode(frozen, 'on')
    with pytest.raises(ProtocolError, match='400'):
        mode(revision, 'sometimes')
    assert client.request('/v1/target')['box_mode'] == 'off'
    assert np.all(image('panel', revision) == 15)
    x, y = BOX[:2]
    np.testing.assert_array_equal(image('reference', revision)[y, x], [255, 0, 0])

    # The core already has its input when the operator switches back to drawing boxes.
    core.hook = lambda: mode(revision, 'on')
    images = frames()
    client.predict(np.zeros(14), images, prompt='')
    raw = images['cam_high']
    composed = scene.hint_layout is HintLayout.REFERENCE_PANEL
    expected = training_jpeg(np.concatenate((rgb(15), raw), axis=1)) if composed else raw
    np.testing.assert_array_equal(core.calls[0][1]['cam_high'], expected)
    trace_url = '/v1/action-trace?revision=' + revision
    first_trace = client.request(trace_url)
    assert first_trace['chunk'] == 1

    core.hook = lambda: None
    preview = image('panel', revision)
    for offset in ([0, 640] if composed else [0]):
        np.testing.assert_array_equal(preview[y, offset + x], [255, 0, 0])
    client.predict(np.zeros(14), images, prompt='')
    np.testing.assert_array_equal(core.calls[1][1]['cam_high'], training_jpeg(preview))

    second_trace = client.request(trace_url)
    for value in ('off', 'auto'):
        status = mode(revision, value)
        assert (status['revision'], status['predictions'], status['bbox_xyxy']) == (revision, 2, BOX)
        panel = image('panel', revision)
        np.testing.assert_array_equal(panel[:, -640:], raw)  # Auto resumes after the first prediction.
        if composed:
            np.testing.assert_array_equal(panel[y, x], [255, 0, 0] if value == 'auto' else [15] * 3)
    assert client.request(trace_url) == second_trace
    mode(revision, 'on')
    assert scene.reset(revision)['box_mode'] == 'auto'


def test_inflight_reset_rejects_old_predictions_and_never_queues(live):
    client, core, scene = live
    select(scene)
    old_revision = scene.revision
    def change_target():
        with pytest.raises(ProtocolError, match='503'):
            client.predict(np.zeros(14), frames(), prompt='test')
        scene.reset(scene.revision)
    core.hook = change_target
    with pytest.raises(ProtocolError, match='409'):
        client.predict(np.zeros(14), frames(), prompt='test')
    assert len(core.calls) == 1 and scene.predictions == 0
    with pytest.raises(ProtocolError, match='409'):
        client.request('/v1/action-trace?revision=' + old_revision)
    with pytest.raises(ProtocolError, match='404'):
        client.request('/v1/action-trace?revision=' + scene.revision)


@pytest.mark.parametrize('layout', list(HintLayout))
def test_explicit_frame_index_and_failed_predictions(layout):
    scene, core = Scene(hint_layout=layout), Core()
    select(scene)
    policy = PickupPolicy(core, scene)
    def fail():
        raise RuntimeError('failed sampling')
    core.hook = fail
    with pytest.raises(RuntimeError):
        policy.infer(np.zeros(14), frames(), '')
    assert scene.predictions == 0
    core.hook = lambda: None
    def assert_input(index):
        expected, _ = scene.panel(scene.revision, frames()['cam_high'], index, for_model=True)
        np.testing.assert_array_equal(core.calls[-1][1]['cam_high'], expected)
    policy.infer(np.zeros(14), frames(), '')
    assert_input(0)
    policy.infer(np.zeros(14), frames(), '', frame_index=4)
    assert_input(4)
    policy.infer(np.zeros(14), frames(), '', frame_index=0)
    assert_input(0)
    with pytest.raises(RequestError):
        policy.infer(np.zeros(14), frames(), '', frame_index=-1)
    scene.reset(scene.revision)
    select(scene)
    policy.infer(np.zeros(14), frames(), '')
    assert_input(0)


def test_lowpass_step_response_and_chunk_restart(live):
    client, core, scene = live
    select(scene)
    target = np.arange(1, 15, dtype=np.float32) / 16
    raw = np.tile(target, (50, 1))
    raw[0] = -target
    raw[:, 6] = np.arange(50) % 2
    raw[:, 13] = 1 - raw[:, 6]
    raw.setflags(write=False)
    core.actions = raw

    # Closed-form step response from -target to +target with alpha=0.5.
    initial_weight = 0.5 ** np.arange(50)[:, None]
    expected = (initial_weight * raw[0] + (1 - initial_weight) * target).astype(np.float32)
    expected[:, [6, 13]] = raw[:, [6, 13]]
    images = frames()
    trace_url = '/v1/action-trace?revision=' + scene.revision
    with pytest.raises(ProtocolError, match='404'):
        client.request(trace_url)
    for chunk in (1, 2):
        reply = client.predict(np.zeros(14), images, prompt='')
        np.testing.assert_array_equal(reply['actions'], expected)
        trace = client.request(trace_url)
        assert trace['revision'] == scene.revision and trace['chunk'] == chunk
        assert trace['fps'] == 50 and trace['action_lowpass_alpha'] == 0.5
        np.testing.assert_array_equal(trace['raw'], raw)
        np.testing.assert_array_equal(trace['filtered'], reply['actions'])
        assert len(core.calls) == scene.predictions == chunk

    core.actions = np.full_like(raw, np.nan)
    with pytest.raises(ProtocolError, match='500'):
        client.predict(np.zeros(14), images, prompt='')
    assert client.request(trace_url) == trace
    scene.reset(scene.revision)
    with pytest.raises(ProtocolError, match='409'):
        client.request(trace_url)
    with pytest.raises(ProtocolError, match='404'):
        client.request('/v1/action-trace?revision=' + scene.revision)


@pytest.mark.parametrize('alpha', [0.25, 1.0])
def test_custom_lowpass_weight_and_bypass(alpha):
    raw = np.zeros((50, 14), np.float32)
    raw[-1] = np.arange(1, 15)
    expected = raw.copy()
    expected[-1, :6] *= alpha
    expected[-1, 7:13] *= alpha
    scene = Scene()
    select(scene)
    policy = PickupPolicy(Core(raw), scene, action_lowpass_alpha=alpha)
    actions = policy.infer(np.zeros(14), frames(), '')
    np.testing.assert_array_equal(actions, expected)
    original = raw.copy()
    raw[:] = 1
    actions[:] = -1
    trace = scene.action_trace(scene.revision)
    np.testing.assert_array_equal(trace['raw'], original)
    np.testing.assert_array_equal(trace['filtered'], expected)


def test_layout_and_lowpass_alpha_are_part_of_model_identity():
    ids = {PickupPolicy(Core(), Scene(hint_layout=layout), action_lowpass_alpha=alpha).info.model_id
           for layout in HintLayout for alpha in (0.5, 1.0)}
    assert len(ids) == 2 * len(HintLayout)


def test_guarded_arm_seed_is_local_to_each_joint_and_observation():
    scene = Scene(hint_layout='native')
    select(scene)
    state = np.zeros(14, dtype=np.float32)
    raw = np.zeros((50, 14), dtype=np.float32)
    # The recorded shoulder spike, relative to the preceding hold position.
    state[1] = .0052
    raw[:5, 1] = [.2142, .0330, .0236, .0075, -.0046]
    raw[:5, 7] = [-.2, -.01, -.04, -.02, -.03]
    # The median would cross the measured pose, advance a ramp, or enlarge step 1.
    state[8] = .163
    raw[:5, 8] = [.108, .198, .198, .094, .222]
    raw[:5, 3] = [.01, .02, .03, .04, .05]
    raw[:5, 4] = [.2, .199, .1, .08, .09]
    raw[:, 6] = np.arange(50) % 2
    raw[:, 13] = 1 - raw[:, 6]
    raw.setflags(write=False)
    policy = PickupPolicy(Core(raw), scene, action_lowpass_alpha=.25, arm_seed='guarded-median5')
    seeded = raw.copy()
    seeded[0, [1, 7]] = [.0236, -.03]
    expected = PickupPolicy(Core(seeded), scene, action_lowpass_alpha=.25).infer(state, frames(), '')
    with serving(scene, policy=policy) as client:
        assert client.hello()['arm_seed'] == 'guarded-median5'
        result = client.predict(state, frames(), prompt='')
        trace = client.request('/v1/action-trace?revision=' + scene.revision)
        assert trace['arm_seed'] == 'guarded-median5' and not trace['gripper_median3']
        np.testing.assert_array_equal(trace['raw'], raw)
        np.testing.assert_array_equal(trace['filtered'], expected)
        np.testing.assert_array_equal(result['actions'], expected)
        # Reusing the same prediction from a different measured pose must change the seed decision.
        result = client.predict(raw[0], frames(), prompt='')
        np.testing.assert_array_equal(result['actions'][0], raw[0])


@pytest.mark.parametrize('alpha', [.25, 1.0])
def test_optional_gripper_median_removes_interior_spikes_only(alpha):
    scene = Scene()
    select(scene)
    raw = np.linspace(0, 1, 50, dtype=np.float32)[:, None] * np.ones((1, 14), np.float32)
    raw[:, 13] = raw[::-1, 6]
    expected = raw.copy()
    raw[10, 6], raw[20, 13] = 1.0, 0.0
    # Each impulse also lies in the next sample's centered window on the ramp.
    expected[10:12, 6] = raw[11:13, 6]
    expected[20:22, 13] = raw[21:23, 13]
    raw.setflags(write=False)
    core = Core(raw)
    baseline = PickupPolicy(core, scene, action_lowpass_alpha=alpha).infer(np.zeros(14), frames(), '')
    policy = PickupPolicy(core, scene, action_lowpass_alpha=alpha, gripper_median3=True)
    result = policy.infer(np.zeros(14), frames(), '')
    np.testing.assert_array_equal(result[:, 6::7], expected[:, 6::7])
    np.testing.assert_array_equal(result[[0, -1]], baseline[[0, -1]])
    np.testing.assert_array_equal(result.reshape(50, 2, 7)[:, :, :6], baseline.reshape(50, 2, 7)[:, :, :6])
    np.testing.assert_array_equal(scene.action_trace(scene.revision)['raw'], raw)


def test_pickup_filter_options_change_identity_and_reject_ambiguous_settings():
    ids = {PickupPolicy(Core(), Scene(), arm_seed=seed, gripper_median3=grip).info.model_id
           for seed in ('first', 'guarded-median5') for grip in (False, True)}
    assert len(ids) == 4
    for seed in ('guarded-median5', 'other'):
        with pytest.raises(ValueError, match='arm_seed'):
            PickupPolicy(Core(), Scene(), arm_seed=seed, action_lowpass_alpha=1)


def test_native_video_preview_marks_only_the_selected_frame_when_seeking():
    scene = Scene(hint_layout=HintLayout.NATIVE)
    scene.update(rgb(20), frame_id='video-17')
    scene.freeze(scene.revision)
    scene.confirm(scene.revision, BOX)
    for index, value in [(17, 20), (18, 21), (17, 20)]:
        scene.update(rgb(value), frame_id=f'video-{index}')
        head, _ = scene.panel(scene.revision, video_preview=True)
        expected = [255, 0, 0] if index == 17 else [value] * 3
        np.testing.assert_array_equal(head[BOX[1], BOX[0]], expected)
    assert scene.predictions == 0


def test_assets_do_not_fall_back_to_pillow(tmp_path):
    pytest.importorskip('yaml')
    from lingbot_pillow_inference.model import PROJECT
    with pytest.raises(ValueError, match='pickup'):
        with pickup_assets(None, PROJECT/'assets'):
            pytest.fail('accepted pillow statistics')
    with pytest.raises(ValueError, match='Missing'):
        with pickup_assets(None, tmp_path):
            pytest.fail('accepted missing assets')


@pytest.mark.parametrize('layout', list(HintLayout))
def test_load_pickup_export_without_mutating_training_files(tmp_path, layout):
    yaml = pytest.importorskip('yaml')
    from lingbot_pillow_inference.model import PROJECT
    from linbot_vla_server.model import PROFILE, TOKENIZER
    model_cfg = yaml.safe_load((PROJECT/'assets/training_config.yaml').read_text())
    robot = yaml.safe_load((PROJECT/'assets/robot_config.yaml').read_text())
    model_cfg['data'].update(data_name=PROFILE)
    model_cfg['data'].pop('img_size')
    robot['actions'][0]['action.arm.position']['subtract_state'] = False
    files = {
        'configs/train.yaml': yaml.safe_dump(model_cfg),
        f'configs/robot_configs/{PROFILE}.yaml': yaml.safe_dump(robot),
        f'assets/norm_stats/{PROFILE}.json': json.dumps({'horizon': 50, 'norm_stats': {
            f'{prefix}.{axis}.position': {'mean': [0] * n, 'std': [1] * n}
            for prefix in ['observation.state', 'action'] for axis, n in [('arm', 12), ('effector', 2)]}}),
        'export_manifest.json': json.dumps({'settings': dict(profile=PROFILE, hint_layout=layout.value,
            box_frames=1, horizon=50, tasks=['Pick the red target.'])}),
        f'{TOKENIZER}/tokenizer.json': '{}',
    }
    for name, contents in files.items():
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    with pickup_assets(None, tmp_path, hint_layout=layout) as (deployed, prompt):
        assert prompt == 'Pick the red target.'
        assert yaml.safe_load((deployed/'training_config.yaml').read_text())['data']['img_size'] == 256
        assert (deployed/'norm_stats.json').read_text() == files[f'assets/norm_stats/{PROFILE}.json']
    assert not deployed.exists()
    assert all((tmp_path/name).read_text() == content for name, content in files.items())
    other = next(item for item in HintLayout if item != layout)
    with pytest.raises(ValueError, match='--hint-layout'):
        with pickup_assets(None, tmp_path, hint_layout=other):
            pytest.fail('accepted the wrong image layout')
    robot['actions'][0]['action.arm.position']['subtract_state'] = True
    (tmp_path/f'configs/robot_configs/{PROFILE}.yaml').write_text(yaml.safe_dump(robot))
    with pytest.raises(ValueError, match='absolute'):
        with pickup_assets(None, tmp_path, hint_layout=layout):
            pytest.fail('accepted a relative-action config')


@pytest.mark.parametrize('layout', list(HintLayout))
@pytest.mark.parametrize('timing', ['persistent', 'first_frame'])
def test_release_assets_and_manifest(tmp_path, layout, timing):
    yaml = pytest.importorskip('yaml')
    from lingbot_pillow_inference.model import PROJECT
    from linbot_vla_server.model import TOKENIZER
    profile = 'aloha_release_rgb3'
    training = yaml.safe_load((PROJECT/'assets/training_config.yaml').read_text())
    robot = yaml.safe_load((PROJECT/'assets/robot_config.yaml').read_text())
    training['data']['data_name'] = profile
    robot['actions'][0]['action.arm.position']['subtract_state'] = False
    stats = {'norm_stats': {f'{prefix}.{axis}.position': {'mean': [0] * n, 'std': [1] * n}
             for prefix in ('observation.state', 'action') for axis, n in [('arm', 12), ('effector', 2)]}}
    settings = dict(profile=profile, hint_layout=layout.value, horizon=50, tasks=[PLACE_PROMPT],
                    release_point_mode=timing, box_frames=30)
    files = {'configs/train.yaml': yaml.safe_dump(training), f'configs/robot_configs/{profile}.yaml': yaml.safe_dump(robot),
             f'assets/norm_stats/{profile}.json': json.dumps(stats), f'{TOKENIZER}/tokenizer.json': '{}',
             'export_manifest.json': json.dumps({'settings': settings})}
    for name, value in files.items():
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    with guided_assets(None, tmp_path, mode='place', hint_layout=layout) as (deployed, prompt, rule):
        assert prompt == PLACE_PROMPT and rule == timing
        assert json.loads((deployed/'norm_stats.json').read_text()) == stats
        with guided_assets(None, deployed, mode='place', hint_layout=layout) as (_, _, default):
            assert default == 'persistent'
        with pytest.raises(ValueError, match='aloha_pickup_rgb3'):
            with pickup_assets(None, deployed):
                pytest.fail('accepted release assets for pickup')
    other = 'persistent' if timing == 'first_frame' else 'first_frame'
    with pytest.raises(ValueError, match='release_point_mode'):
        with guided_assets(None, tmp_path, mode='place', hint_layout=layout, release_point_mode=other):
            pytest.fail('accepted conflicting point timing')
    with pytest.raises(ValueError, match='--hint-layout'):
        with guided_assets(None, tmp_path, mode='place', hint_layout=next(x for x in HintLayout if x != layout)):
            pytest.fail('accepted conflicting hint layout')


@pytest.mark.parametrize('mode,precision,layout,alpha', [('plain', 'fp32', None, None), ('pickup', 'bf16', None, None),
                                                         ('pickup', 'bf16', 'native', 0.25),
                                                         ('place', 'bf16', 'reference_panel', None),
                                                         ('place', 'bf16', 'native', 0.25)])
def test_launch_selects_camera_profile_and_precision(monkeypatch, mode, precision, layout, alpha, tmp_path):
    import sys
    from contextlib import nullcontext
    from unittest.mock import MagicMock
    from linbot_vla_server import __main__ as launch
    launched = {}
    def create(checkpoint, **kwargs):
        launched.update(kwargs)
        core = Core()
        core.smoke = lambda count, seed: {'warmed': count}
        return core
    def serve(*args, **kwargs):
        launched['server'] = (args, kwargs)
        launched['httpd'] = MagicMock()
        return launched['httpd']
    class Probe:
        def setsockopt(self, *args): pass
        def bind(self, address): pass
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setattr(launch, 'socket', SimpleNamespace(socket=lambda: nullcontext(Probe()),
                                                        SOL_SOCKET=1, SO_REUSEADDR=2))
    guided = mode != 'plain'
    prompt = {'pickup': PICKUP_PROMPT, 'place': PLACE_PROMPT, 'plain': launch.PROMPT}[mode]
    monkeypatch.setattr(launch, 'GuidedCore' if guided else 'PillowPolicy', create)
    def assets(*args, hint_layout, **kwargs):
        assert hint_layout.value == (layout or 'reference_panel')
        assert kwargs['mode'] == mode
        return nullcontext((tmp_path, prompt, 'persistent' if mode == 'place' else None))
    monkeypatch.setattr(launch, 'guided_assets', assets)
    monkeypatch.setattr(launch, 'make_server' if guided else 'make_plain_server', serve)
    options = ['--hint-layout', layout] if layout else []
    if guided:
        options += ['--trace-dir', str(tmp_path)]
    if alpha is not None:
        options += ['--action-lowpass-alpha', str(alpha), '--arm-seed', 'guarded-median5', '--gripper-median3']
    launch.main(['--mode', mode, '--precision', precision, '--checkpoint', 'global_step_10', *options])
    assert launched['compile_model'] == (precision == 'bf16')
    assert launched['prompt'] == prompt
    assert launched['server'][0][0] == ('127.0.0.1', 8000)
    if guided:
        assert launched['server'][0][1].mode == mode
        assert launched['server'][0][1].hint_layout == launched['hint_layout'] == (layout or 'reference_panel')
        assert launched['server'][1]['policy'].action_lowpass_alpha == (0.5 if alpha is None else alpha)
        session = json.loads(next(tmp_path.glob('server-*.jsonl')).read_text().splitlines()[0])
        assert session['mode'] == mode
        assert session['arm_seed'] == ('first' if alpha is None else 'guarded-median5')
        assert session['gripper_median3'] is (alpha is not None)
    launched['httpd'].serve_forever.assert_called_once()


@pytest.mark.parametrize('value', ['0', '-0.1', '1.1', 'nan', 'inf'])
def test_launch_rejects_invalid_lowpass_alpha(value, capsys):
    from linbot_vla_server.__main__ import main
    with pytest.raises(SystemExit) as exc:
        main(['--checkpoint', 'unused', '--action-lowpass-alpha', value])
    assert exc.value.code == 2
    assert '--action-lowpass-alpha' in capsys.readouterr().err


@pytest.mark.parametrize('options', [
    ['--checkpoint', 'unused', '--mode', 'plain', '--arm-seed', 'guarded-median5'],
    ['--checkpoint', 'unused', '--mode', 'pickup', '--release-point-mode', 'persistent'],
    ['--demo', 'unused', '--gripper-median3'],
    ['--checkpoint', 'unused', '--arm-seed', 'unknown'],
    ['--checkpoint', 'unused', '--action-lowpass-alpha', '1', '--arm-seed', 'guarded-median5'],
])
def test_pickup_only_filters_fail_early(options):
    from linbot_vla_server.__main__ import main
    with pytest.raises(SystemExit) as exc:
        main(options)
    assert exc.value.code == 2


def test_pickup_trace_correlates_and_keeps_each_request(tmp_path):
    from contextlib import ExitStack
    from linbot_vla_server.pickup_trace import open_trace
    scene = Scene(hint_layout='native')
    core = Core(np.arange(700, dtype=np.float32).reshape(50, 14)/1000)
    policy = PickupPolicy(core, scene, action_lowpass_alpha=.25)
    with ExitStack() as stack:
        trace = open_trace(stack, tmp_path, 'server', model_id=policy.info.model_id)
        with serving(scene, policy=policy, trace=trace) as client:
            with pytest.raises(ProtocolError, match='428'):
                client.predict(np.zeros(14), frames(), prompt='')
            select(scene)
            saved = core.actions.copy()
            core.hook = lambda: scene.set_box_mode(scene.revision, 'off')
            first = client.predict(np.zeros(14), frames(), prompt='private-text')
            core.actions.fill(0)
            second = client.predict(np.ones(14), frames(), prompt='')
            scene.reset(scene.revision)
    text = trace.path.read_text()
    assert 'private-text' not in text and 'cam_high' not in text and 'images' not in text
    session, failed, a, b, end = map(json.loads, text.splitlines())
    assert session['model_id'] == policy.info.model_id and end['dropped'] == 0
    assert failed['status'] == 428 and failed['request_id'] and 'raw' not in failed
    assert [a['chunk'], b['chunk']] == [1, 2]
    assert [a['box_mode'], b['box_mode']] == ['auto', 'off']
    assert [a['frame_index'], b['frame_index']] == [0, 1]
    assert a['revision'] == b['revision'] != scene.revision
    np.testing.assert_array_equal(a['raw'], saved)
    assert a['raw'] != a['filtered']
    for row, result in ((a, first), (b, second)):
        assert row['request_id'] == result['request_id'] and row['status'] == 200
        np.testing.assert_array_equal(row['filtered'], result['actions'])
        assert row['total_ms'] >= row['inference_ms'] >= 0


def test_pickup_trace_bounded_and_recovers(tmp_path, monkeypatch):
    from contextlib import ExitStack
    from linbot_vla_server import pickup_trace
    with ExitStack() as stack:
        trace = pickup_trace.open_trace(stack, tmp_path, 'client')
        trace.emit('bad', data=float('nan'))
        trace.emit('ok', data=np.arange(3))
    session, event, end = map(json.loads, trace.path.read_text().splitlines())
    assert event['data'] == [0, 1, 2] and end['dropped'] == 1
    assert trace.path.stat().st_mode & 0o077 == 0
    with ExitStack() as stack:
        assert pickup_trace.open_trace(stack, trace.path, 'client') is None
        monkeypatch.setattr(pickup_trace, 'MAX_BYTES', 512)
        small = pickup_trace.open_trace(stack, tmp_path, 'server')
        small.emit('big', data='a'*800)
    assert 0 < small.path.stat().st_size <= 512


@pytest.mark.parametrize('mode,key,coords', [('pickup', 'bbox_xyxy', BOX), ('place', 'point_xy', [120, 87])])
def test_client_guidance_transaction(mode, key, coords):
    scene, core = Scene(mode=mode, hint_layout='native'), Core()
    with serving(scene, policy=GuidedPolicy(core, scene)) as client:
        info = client.hello()
        assert info['target_submit'] == 'v1' and info['default_prompt'] == scene.prompt
        source = rgb(28)
        body = dict(mode=mode, model_id=info['model_id'], revision=scene.revision, prompt='客户指令',
                    cam_high=base64.b64encode(zlib.compress(source.tobytes())).decode(), **{key: coords})

        def submit(**updates):
            return client.request('/v1/target/submit', json.dumps({**body, **updates}).encode())

        ready = submit()
        assert ready['stage'] == 'ready' and ready[key] == coords and ready['prompt'] == body['prompt']
        assert ready['frozen_id'] == ready['frame_id'] and ready['revision'] != body['revision']
        assert not core.calls and scene.predictions == 0
        np.testing.assert_array_equal(scene.frozen, source)
        with pytest.raises(ProtocolError, match='409'):
            submit()  # replay of a committed request
        body['revision'] = ready['revision']
        for update in [{'cam_high': 'invalid'}, {'prompt': '  '}, {key: [-1, 3]}, {'mode': 'release'},
                       {'bbox_xyxy': BOX, 'point_xy': [1, 2]}]:
            with pytest.raises(ProtocolError, match='400'):
                submit(**update)
        with pytest.raises(ProtocolError, match='409'):
            submit(model_id='other')
        assert scene.revision == ready['revision'] and scene.latest[0] == ready['frame_id'] and not core.calls
        live = frames()
        def predict(revision):
            return client.request('/v1/predict', json.dumps(dict(schema=info['schema'], model_id=info['model_id'],
                request_id='guided', state=[0]*14, prompt='', target_id=revision,
                images={k: base64.b64encode(zlib.compress(v.tobytes())).decode() for k, v in live.items()})).encode())
        with pytest.raises(ProtocolError, match='409'):
            predict('old')
        assert not core.calls
        predict(ready['revision'])
        assert core.calls[-1][-1] == body['prompt'] and scene.predictions == 1
        np.testing.assert_array_equal(scene.latest[1], live['cam_high'])
        np.testing.assert_array_equal(scene.frozen, source)
        scene.set_hint_mode(scene.revision, 'off')
        changed = submit(prompt='再次提交')
        assert changed['predictions'] == 0 and changed[scene.visibility_key] == 'auto'
        assert changed['revision'] != ready['revision']
        with pytest.raises(ProtocolError, match='409'):
            predict(ready['revision'])
        assert len(core.calls) == 1
