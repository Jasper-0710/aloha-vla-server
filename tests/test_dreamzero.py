"""CPU-only DreamZero adapter/HTTP tests. No torch, ROS, real weights, or GPU."""
import base64
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

import numpy as np

from aloha_vla_server import dreamzero_checkpoint as adapter
from aloha_vla_server import dreamzero_http as http
from aloha_vla_server import dreamzero_server as cli
from aloha_vla_server.contracts import CAMERAS, IMAGE_SHAPE, parse_http_info, service_info

TASK = 'Flip the pillow over so the side with the red tape faces up.'


def info():
    return dict(service_info('dreamzero-test-step4000-bf16-abc', [24, 14], 50.0, False, 4000).as_dict(),
                default_prompt=TASK, model_family='dreamzero')


def fixture():
    q = np.arange(14, dtype=np.float32) / 10
    frames = [np.full(IMAGE_SHAPE, n, dtype=np.uint8) for n in (10, 30, 90)]
    body = dict(schema=http.SCHEMA, request_id='one', model_id=info()['model_id'], prompt='', state=q.tolist(),
                images={k: base64.b64encode(zlib.compress(v.tobytes())).decode('ascii')
                        for k, v in reversed(list(zip(CAMERAS, frames)))})
    return q, frames, body


def request(handler, body=b'', *, method='POST', path='/v1/predict', headers=None, raw=None):
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    if headers is None:
        headers = [('Content-Type', 'application/json'), ('Content-Length', str(len(body)))]
    raw = raw if raw is not None else (f'{method} {path} HTTP/1.0\r\n' +
          ''.join(f'{k}: {v}\r\n' for k, v in headers) + '\r\n').encode() + body
    conn, out = Mock(), io.BytesIO()
    conn.sendall.side_effect = out.write
    conn.makefile.return_value = io.BytesIO(raw)
    with patch.object(handler, 'log_message'):
        handler(conn, ('127.0.0.1', 42), object())
    head, data = out.getvalue().split(b'\r\n\r\n', 1)
    return int(head.split()[1]), json.loads(data)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.q, self.frames, self.body = fixture()
        self.run = Mock(return_value=np.tile(self.q, (24, 1)))
        self.handler = http.handler(self.run, info())

    def test_info_and_real_request_parser(self):
        code, value = request(self.handler, method='GET', path='/v1/info')
        self.assertEqual(code, 200)
        contract = parse_http_info(value)
        self.assertEqual((contract.action_shape, contract.fps), ((24, 14), 50.0))
        self.run.assert_not_called()
        code, value = request(self.handler, self.body)
        self.assertEqual(code, 200)
        self.assertEqual(value['request_id'], 'one')
        self.assertEqual(value['model_id'], info()['model_id'])
        self.assertEqual(value['action_space'], http.ACTION_SPACE)
        np.testing.assert_equal(value['actions'], np.tile(self.q, (24, 1)))
        q, frames = self.run.call_args.args
        np.testing.assert_equal(q, self.q)
        for actual, expected in zip(frames, self.frames):
            np.testing.assert_equal(actual, expected)  # Camera key order not insertion order.
        self.assertGreaterEqual(value['inference_ms'], 0)

    def test_task_is_not_silently_ignored(self):
        self.body['prompt'] = 'pick up a cup'
        self.assertEqual(request(self.handler, self.body)[0], 400)
        self.run.assert_not_called()
        self.body['prompt'] = TASK
        self.assertEqual(request(self.handler, self.body)[0], 200)

    def test_wrong_model_id(self):
        self.body['model_id'] = 'act-another-checkpoint'
        self.assertEqual(request(self.handler, self.body)[0], 409)
        self.run.assert_not_called()

    def test_bad_state_camera_and_prompt(self):
        bads = [('state', [0] * 13), ('state', [True] * 14), ('state', ['1'] * 14),
                ('state', [1e100] * 14), ('prompt', None), ('prompt', 'a'*4097),
                ('request_id', ''), ('images', {}), ('schema', 'act.v1')]
        for key, value in bads:
            with self.subTest(key=key, value=str(value)[:40]):
                body = dict(self.body, **{key: value})
                self.assertEqual(request(self.handler, body)[0], 400)
        self.run.assert_not_called()

    def test_invalid_json_and_http_framing(self):
        for body in (b'{}', b'[]', b'{', b'{"state":NaN}', b'{"a":1,"a":2}', b'\xff'):
            self.assertEqual(request(self.handler, body)[0], 400)
        valid = json.dumps(self.body).encode()
        for headers in (
            [('Content-Type', 'application/json')],
            [('Content-Length', '0')],
            [('Content-Length', '-1')],
            [('Content-Length', str(http.MAX_REQUEST_BYTES + 1))],
            [('Content-Length', str(len(valid))), ('Content-Length', str(len(valid)))],
            [('Content-Type', 'text/plain'), ('Content-Length', str(len(valid)))],
            [('Transfer-Encoding', 'chunked'), ('Content-Length', str(len(valid)))],
            [('Content-Type', 'application/json'), ('Content-Length', str(len(valid)+1))],
        ):
            self.assertEqual(request(self.handler, valid, headers=headers)[0], 400)
        self.run.assert_not_called()
        self.assertEqual(request(self.handler, path='/not-found')[0], 404)
        self.assertEqual(request(self.handler, method='GET', path='/not-found')[0], 404)

    def test_decompression_limits_and_corruption(self):
        good = base64.b64decode(self.body['images'][CAMERAS[0]])
        for data in (b'bad', good[:-1], good+b'trailing', zlib.compress(b'short'),
                     zlib.compress(b'0' * (http.IMAGE_BYTES + 10000))):
            body = copy.deepcopy(self.body)
            body['images'][CAMERAS[0]] = base64.b64encode(data).decode()
            self.assertEqual(request(self.handler, body)[0], 400)
        self.run.assert_not_called()

    def test_invalid_model_output_and_failure(self):
        for value in (np.zeros((50, 14)), np.zeros((24, 13)), np.full((24,14), np.nan),
                      np.ones((24,14), dtype=bool)):
            self.run.return_value = value
            with patch.object(http.log, 'exception'):
                self.assertEqual(request(self.handler, self.body)[0], 500)
        self.run.side_effect = RuntimeError('GPU failed')
        with patch.object(http.log, 'exception'):
            self.assertEqual(request(self.handler, self.body)[0], 500)
        self.run.side_effect = None
        self.run.return_value = np.tile(self.q, (24,1))
        self.assertEqual(request(self.handler, self.body)[0], 200)  # Lock is released on all failures.

    def test_busy_rejects_instead_of_queueing_old_observations(self):
        entered, release = threading.Event(), threading.Event()
        results = []
        def slow(q, frames):
            entered.set()
            if not release.wait(5):
                raise TimeoutError('Test did not release fake model')
            return np.tile(q, (24,1))
        handler = http.handler(slow, info())
        worker = threading.Thread(target=lambda: results.append(request(handler, self.body)))
        worker.start()
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(request(handler, self.body)[0], 503)
            self.assertEqual(request(handler, method='GET', path='/v1/info')[0], 200)
        finally:
            release.set()
            worker.join(5)
        self.assertEqual(results[0][0], 200)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ckpt = self.root/'checkpoints/pillow_lora/checkpoint-4000'
        self.ckpt.mkdir(parents=True)
        (self.ckpt/'experiment_cfg').mkdir()
        for path, data in [(self.ckpt/'model.safetensors', b'tuned'),
                           (self.ckpt/'config.json', b'{}'),
                           (self.ckpt/'experiment_cfg/metadata.json', b'{}'),
                           (self.root/'base.safetensors', b'base'), (self.root/'wan.bin', b'wan')]:
            path.write_bytes(data)
        (self.root/'data/train').mkdir(parents=True)
        self.verified = SimpleNamespace(tuned_files=[self.ckpt/'model.safetensors'],
            base_files=[self.root/'base.safetensors'], wan=self.root, tokenizer=self.root, config={})
        self.context = Mock()
        self.context.__enter__ = Mock(return_value=(object(), Mock()))
        self.context.__exit__ = Mock(return_value=False)
        self.hooks = SimpleNamespace(task=TASK, wan_files=['wan.bin'], train_layout=Mock(return_value='layout'),
            recipe=Mock(return_value=self.verified), select_gpu=Mock(), single_gpu_mask=Mock(),
            independent_policy=Mock(return_value=self.context), infer=Mock())
        self.patch = patch.object(adapter, 'dreamzero_hooks', return_value=self.hooks)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def policy(self, **kwargs):
        return adapter.DreamZeroCheckpointPolicy('checkpoints/pillow_lora/checkpoint-4000',
                                                 'data/train', self.root, **kwargs)

    def test_preflight_is_cpu_only_and_paths_are_separate(self):
        policy = self.policy(gpu=3)
        self.assertEqual(policy.checkpoint, self.ckpt)
        self.hooks.recipe.assert_called_once_with(self.ckpt, self.root/'data/train', 'layout', None)
        self.hooks.select_gpu.assert_not_called()
        self.hooks.independent_policy.assert_not_called()
        self.assertEqual(policy.info.action_shape, (24,14))
        self.assertTrue(policy.info.model_id.startswith('dreamzero-'))
        self.assertFalse(policy.info_dict()['execution_supported'])
        self.assertEqual(policy.info_dict()['default_prompt'], TASK)

    def test_wrong_model_family_and_invalid_options(self):
        bad = self.root/'act.ckpt'
        bad.write_bytes(b'ACT')
        with self.assertRaisesRegex(ValueError, 'not ACT'):
            adapter.DreamZeroCheckpointPolicy(bad, 'data/train', self.root)
        for kwargs in ({'gpu':0}, {'gpu':7}, {'seed':-1}, {'weight_mode':'act'}):
            with self.assertRaises(ValueError):
                self.policy(**kwargs)

    def test_explicit_component_paths(self):
        self.policy(base='.', wan='.', tokenizer='.')
        self.hooks.recipe.assert_called_once_with(self.ckpt, self.root/'data/train', 'layout', self.root,
                                                  wan_override=self.root, tokenizer_override=self.root)

    def test_model_identity_changes_for_weights_seed_and_precision(self):
        original = self.policy().info.model_id
        self.assertEqual(self.policy().info.model_id, original)
        self.assertNotEqual(self.policy(seed=42).info.model_id, original)
        self.assertNotEqual(self.policy(weight_mode='int8-weight-only').info.model_id, original)
        (self.ckpt/'model.safetensors').write_bytes(b'new-tuned')
        self.assertNotEqual(self.policy().info.model_id, original)

    def test_infer_reuses_official_absolute_actions_and_cleans_up(self):
        policy = self.policy(gpu=2)
        q, frames, _ = fixture()
        images = dict(reversed(list(zip(CAMERAS, frames))))
        actions = np.tile(q, (24,1))
        self.hooks.infer.return_value = actions
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=Mock()))
        with patch.dict(sys.modules, {'torch':fake_torch}):
            with policy:
                np.testing.assert_equal(policy.infer(q, images, TASK), actions)  # No extra q addition.
                self.hooks.select_gpu.assert_called_once_with(2)
                for actual, expected in zip(self.hooks.infer.call_args.args[1], frames):
                    np.testing.assert_equal(actual, expected)
                with self.assertRaises(ValueError):
                    policy.infer(q, images, 'pick cup')
        self.context.__exit__.assert_called_once_with(None, None, None)
        with self.assertRaises(RuntimeError):
            policy.infer(q, images)

    def test_cli_check_only_never_opens_gpu_or_server(self):
        with patch.object(cli, 'DreamZeroCheckpointPolicy', return_value=self.policy()) as cls, \
                patch.object(cli, 'make_server') as server:
            self.assertEqual(cli.main(['--dreamzero-root', str(self.root), '--checkpoint', str(self.ckpt),
                                       '--train-data', 'data/train', '--check-only']), 0)
        server.assert_not_called()
        self.hooks.independent_policy.assert_not_called()


class IsolationTests(unittest.TestCase):
    def test_dreamzero_import_never_imports_act_or_torch(self):
        code = ('import sys; import aloha_vla_server.dreamzero_server; '
                'assert "torch" not in sys.modules; '
                'assert "aloha_vla_server.act_checkpoint" not in sys.modules')
        subprocess.run([sys.executable, '-B', '-c', code], check=True,
                       cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)

    def test_separate_shell_entry_help(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([str(root/'serve_dreamzero.sh'), '--python', sys.executable, '--help'],
                                cwd='/', capture_output=True, text=True, check=True)
        self.assertIn('--dreamzero-root', result.stdout)
        self.assertIn('--weight-mode', result.stdout)
        self.assertNotIn('--flash-root', result.stdout)


if __name__ == '__main__':
    unittest.main()
