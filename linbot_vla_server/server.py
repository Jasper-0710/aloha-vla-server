"""Pickup/place controls and the existing ALOHA prediction contract on one HTTP origin."""
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
import time
from urllib.parse import parse_qs, urlsplit

from PIL import Image

from aloha_vla_server.contracts import decode_image
from aloha_vla_server.http_server import RequestError, make_handler


class DemoVideo:
    """Read the live half only. Skip frame zero of panels to avoid a first-frame hint."""
    def __init__(self, path):
        import cv2
        self.cv = cv2
        self.lock = Lock()
        self.cap = cv2.VideoCapture(str(path / 'cam_high.mp4' if path.is_dir() else path))
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.first = int(self.width == 1280)
        if (self.width not in (640, 1280) or self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) != 480
                or self.count <= self.first):
            self.close()
            raise ValueError('Expected a 640x480 or 1280x480 cam_high.mp4')

    def read(self, index):
        if not self.first <= index < self.count:
            raise ValueError('Video frame out of range')
        with self.lock:
            if int(self.cap.get(self.cv.CAP_PROP_POS_FRAMES)) != index:
                self.cap.set(self.cv.CAP_PROP_POS_FRAMES, index)
            ok, frame = self.cap.read()
        if not ok:
            raise ValueError('Could not decode demo frame')
        return self.cv.cvtColor(frame[:, -640:], self.cv.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


def make_server(address, scene, *, policy=None, demo=None, trace=None):
    if (policy is None) == (demo is None):
        raise ValueError('Choose a guided policy or a preview video')
    page = Path(__file__).with_name('index.html').read_bytes()
    trace_script = Path(__file__).with_name('action_trace.js').read_bytes()
    busy = Lock()
    base = make_handler(policy.info if policy else None, None)

    class Handler(base):
        prediction_log = None

        def read_json(self):
            body = super().read_json()
            if self.prediction_log is not None and isinstance(body, dict):
                request_id = body.get('request_id')
                if isinstance(request_id, str) and 1 <= len(request_id) <= 80:
                    self.prediction_log['request_id'] = request_id
            return body

        def reply(self, status, value):
            if self.prediction_log is not None:
                self.prediction_log['status'] = status
                if status == 200:
                    self.prediction_log.update(filtered=value['actions'], inference_ms=value['inference_ms'])
                else:
                    self.prediction_log['error'] = value.get('error', '')[:512]
            return super().reply(status, value)

        def log_request(self, code='-', size='-'):
            path = getattr(self, 'path', '').partition('?')[0]
            if code == 200 and (path == '/v1/preview' or
                                (self.command == 'GET' and path in ('/v1/frame.png', '/v1/target', '/v1/action-trace'))):
                return
            super().log_request(code, size)

        def end_headers(self):
            if policy and getattr(self, 'path', '') in ('/v1/predict', '/v1/target/submit', '/v1/target/reset'):
                self.send_header('X-VLA-Model-Id', policy.info.model_id)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
            super().end_headers()

        def send_bytes(self, mime, data, frame_id=None):
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            if frame_id:
                self.send_header('X-Frame-Id', frame_id)
            self.end_headers()
            self.wfile.write(data)

        def image(self, rgb, frame_id=None):
            buf = BytesIO()
            Image.fromarray(rgb).save(buf, 'PNG', compress_level=1)
            self.send_bytes('image/png', buf.getvalue(), frame_id)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                params = parse_qs(url.query)
                if url.path == '/':
                    return self.send_bytes('text/html; charset=utf-8', page)
                if url.path == '/action_trace.js':
                    return self.send_bytes('text/javascript; charset=utf-8', trace_script)
                if url.path == '/v1/target':
                    return self.reply(200, dict(scene.status(),
                        video_frames=demo.count if demo else 0, first_frame=demo.first if demo else 0,
                        model_id=policy.info.model_id if policy else None))
                if url.path == '/v1/action-trace':
                    if demo:
                        return self.reply(503, {'error': 'Preview only. No model is loaded.'})
                    trace = scene.action_trace(params['revision'][0])
                    return self.reply(200, dict(trace, fps=policy.info.fps, **policy.filter_settings))
                if url.path == '/v1/frame.png':
                    if demo:
                        index = int(params.get('frame', [demo.first])[0])
                        scene.update(demo.read(index), frame_id=f'video-{index}')
                    frame_id, rgb = scene.view()
                    return self.image(rgb, frame_id)
                if url.path == '/v1/reference.png':
                    return self.image(scene.reference(params['revision'][0]))
                if url.path == '/v1/panel.png':
                    index = int(params['frame_index'][0]) if 'frame_index' in params else None
                    panel, _ = scene.panel(params['revision'][0], frame_index=index, video_preview=demo is not None)
                    return self.image(panel)
                if url.path == '/v1/info':
                    if demo:
                        return self.reply(503, {'error': 'Preview only. No model is loaded.'})
                    return self.reply(200, dict(policy.info.as_dict(), **scene.settings, **policy.filter_settings,
                                                target_submit='v1', default_prompt=scene.prompt))
                return super().do_GET()
            except RequestError as exc:
                self.reply(exc.status, {'error': str(exc)})
            except (KeyError, ValueError, TypeError) as exc:
                self.reply(400, {'error': str(exc)})
            except (ConnectionResetError, BrokenPipeError):
                pass

        def predict(self, state, images, prompt, body):
            if self.prediction_log is not None:
                self.prediction_log.update(state=state.copy(),
                    receive_decode_ms=(time.monotonic() - self.prediction_log['started']) * 1000)
            if 'target_id' in body and body['target_id'] != self.revision:
                raise RequestError(409, 'Wrong target_id. Read /v1/target again.')
            return policy.infer(state, images, prompt, revision=self.revision,
                                frame_index=body.get('frame_index'), trace=self.prediction_log)

        def do_POST(self):
            if trace is None or self.path != '/v1/predict':
                return self._post()
            row = self.prediction_log = dict(started=time.monotonic(), request_id=None, status=None)
            try:
                return self._post()
            finally:
                self.prediction_log = None
                row['total_ms'] = (time.monotonic() - row['started']) * 1000
                trace.emit('prediction', **row)

        def _post(self):
            if self.headers.get_content_type() != 'application/json':
                return self.reply(400, {'error': 'Expected Content-Type: application/json'})
            if self.path == '/v1/predict':
                if demo:
                    return self.reply(503, {'error': 'Preview only. No model is loaded.'})
                if not busy.acquire(blocking=False):
                    return self.reply(503, {'error': 'Model busy. Retry with a fresh observation.'})
                try:
                    self.revision = scene.status()['revision']
                    if self.prediction_log is not None:
                        self.prediction_log['revision'] = self.revision
                    return super().do_POST()
                finally:
                    busy.release()
            try:
                data = self.read_json()
                if not isinstance(data, dict):
                    raise ValueError('Expected a JSON object')
                if self.path == '/v1/preview' and not demo:
                    frame_id = scene.update(decode_image(data['cam_high']))
                    return self.reply(200, {'frame_id': frame_id})
                if self.path == '/v1/target/submit':
                    if demo:
                        return self.reply(503, {'error': 'Preview only. No model is loaded.'})
                    if data['model_id'] != policy.info.model_id:
                        raise RequestError(409, 'Model identity changed')
                    if data['mode'] != scene.mode or set(data) - {
                            'model_id', 'mode', 'revision', 'cam_high', scene.coordinates_key, 'prompt'}:
                        raise ValueError('Expected ' + scene.mode + ' with ' + scene.coordinates_key)
                    status = scene.submit(data['revision'], decode_image(data['cam_high']),
                                          data[scene.coordinates_key], data.get('prompt'))
                    return self.reply(200, dict(status, model_id=policy.info.model_id))
                if self.path == '/v1/target/freeze':
                    status = scene.freeze(data['revision'], data.get('frame_id'))
                elif self.path == '/v1/target':
                    if 'point_xy' in data and 'bbox_xyxy' in data:
                        raise ValueError('Specify only ' + scene.coordinates_key)
                    status = scene.confirm(data['revision'], data[scene.coordinates_key], data.get('prompt'))
                elif self.path == '/v1/target/' + scene.visibility_key.replace('_', '-'):
                    status = scene.set_hint_mode(data['revision'], data[scene.visibility_key])
                elif self.path == '/v1/target/reset':
                    status = scene.reset(data['revision'])
                else:
                    return self.reply(404, {'error': 'Unknown route'})
                self.reply(200, status)
            except RequestError as exc:
                self.reply(exc.status, {'error': str(exc)})
            except (ValueError, KeyError, TypeError, RecursionError) as exc:
                self.reply(400, {'error': str(exc)})

    return ThreadingHTTPServer(address, Handler)
