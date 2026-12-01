"""Robot-facing aloha.vla.v1 HTTP transport; no torch, ROS, or motor commands.

DreamZero-only transport. The existing ACT entry/transport remains unchanged.
"""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import threading
import time
import zlib

import numpy as np

from .contracts import (ACTION_SPACE, CAMERAS, IMAGE_SHAPE as SHAPE, MAX_REQUEST_BYTES,
                        MAX_RESPONSE_BYTES, SCHEMA, finite_number)

IMAGE_BYTES = math.prod(SHAPE)
log = logging.getLogger(__name__)


class ModelChanged(ValueError):
    """The caller did not negotiate this model's identity."""


def decode_image(value):
    """Bound decompression to one RGB image, including for untrusted input."""
    if not isinstance(value, str):
        raise ValueError('Expected a base64 RGB image string')
    decoder = zlib.decompressobj()
    try:
        pixels = decoder.decompress(base64.b64decode(value, validate=True), IMAGE_BYTES + 1)
    except (ValueError, zlib.error) as exc:
        raise ValueError('Invalid compressed RGB image') from exc
    if (len(pixels) != IMAGE_BYTES or not decoder.eof or decoder.unused_data
            or decoder.unconsumed_tail):
        raise ValueError(f'Expected one RGB uint8 image of shape {SHAPE}')
    return np.frombuffer(pixels, dtype=np.uint8).reshape(SHAPE)


def decode_observation(body, info):
    if not isinstance(body, dict) or body.get('schema') != SCHEMA:
        raise ValueError(f'Expected schema {SCHEMA}')
    if body.get('model_id') != info['model_id']:
        raise ModelChanged('Model identity differs; GET /v1/info and reconnect')
    request_id = body.get('request_id')
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
        raise ValueError('request_id must be 1..80 characters')
    prompt = body.get('prompt')
    if not isinstance(prompt, str) or len(prompt.encode('utf-8')) > 4096:
        raise ValueError('prompt must be text of at most 4096 UTF-8 bytes')
    # observation() uses the fixed training task. Never silently ignore another task.
    if prompt.strip() not in ('', info['default_prompt']):
        raise ValueError(f'This single-task checkpoint only supports: {info["default_prompt"]}')
    state = body.get('state')
    if not isinstance(state, list) or len(state) != 14 or not all(map(finite_number, state)):
        raise ValueError('state must contain 14 finite numbers in recorded qpos space')
    with np.errstate(over='ignore', invalid='ignore'):
        q = np.asarray(state, dtype=np.float32)
    if not np.isfinite(q).all():
        raise ValueError('state exceeds finite float32 range')
    images = body.get('images')
    if not isinstance(images, dict) or set(images) != set(CAMERAS):
        raise ValueError(f'Expected exactly these cameras: {CAMERAS}')
    # Explicit name mapping: never trust JSON insertion order for left/right cameras.
    return request_id, q, [decode_image(images[name]) for name in CAMERAS]


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def _reject_constant(value):
    raise ValueError(f'Non-finite JSON number: {value}')


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON key: {key}')
        result[key] = value
    return result


def handler(run, info):
    """run(q, RGB frames in CAMERAS order) -> absolute float actions [24,14]."""
    busy = threading.Lock()
    info_body = json_bytes(info)

    class Handler(BaseHTTPRequestHandler):
        # Multiple connections may query info, but exactly one may enter inference.
        # The lock is taken BEFORE reading observations: no queued stale predictions.
        timeout = 15.0
        server_version = 'DreamZeroALOHA/1'
        sys_version = ''

        def reply_bytes(self, status, data):
            self.close_connection = True
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Connection', 'close')
            if status == 503:
                self.send_header('Retry-After', '1')
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A disconnected client must not kill the model service.

        def reply(self, status, value):
            self.reply_bytes(status, json_bytes(value))

        def do_GET(self):
            if self.path in ('/v1/info', '/health'):
                self.reply_bytes(200, info_body)
            else:
                self.reply(404, {'error': 'Unknown route'})

        def do_POST(self):
            if self.path != '/v1/predict':
                return self.reply(404, {'error': 'Unknown route'})
            if not busy.acquire(blocking=False):
                return self.reply(503, {'error': 'Model busy; capture a fresh observation and retry'})
            try:
                try:
                    sizes = self.headers.get_all('Content-Length') or []
                    if (self.headers.get('Transfer-Encoding') is not None or len(sizes) != 1
                            or not sizes[0].isascii() or not sizes[0].isdigit()):
                        raise ValueError('Expected one Content-Length; chunked requests are not supported')
                    size = int(sizes[0])
                    if not 0 < size <= MAX_REQUEST_BYTES:
                        raise ValueError(f'Request size must be 1..{MAX_REQUEST_BYTES} bytes')
                    if self.headers.get_content_type() != 'application/json':
                        raise ValueError('Expected Content-Type: application/json')
                    data = self.rfile.read(size)
                    if len(data) != size:
                        raise ValueError('Incomplete request body')
                    body = json.loads(data, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
                    request_id, q, frames = decode_observation(body, info)
                except ModelChanged as exc:
                    return self.reply(409, {'error': str(exc)})
                except (ValueError, TypeError, OverflowError, RecursionError, OSError) as exc:
                    return self.reply(400, {'error': str(exc)})
                try:
                    started = time.perf_counter()
                    actions = np.asarray(run(q, frames))
                    elapsed = (time.perf_counter() - started) * 1000.0
                    if (actions.shape != tuple(info['action_shape']) or actions.dtype.kind not in 'fiu'
                            or not np.isfinite(actions).all()):
                        raise ValueError('Model must return finite numeric absolute actions [24,14]')
                    result = dict(schema=SCHEMA, request_id=request_id, model_id=info['model_id'],
                                  action_space=ACTION_SPACE, actions=actions.tolist(), inference_ms=elapsed)
                    response = json_bytes(result)
                    if len(response) > MAX_RESPONSE_BYTES:
                        raise ValueError('Prediction exceeds response size limit')
                except Exception:
                    log.exception('DreamZero inference failed')
                    return self.reply(500, {'error': 'Inference failed; inspect server log'})
                self.reply_bytes(200, response)
                log.info('request=%s model=%s inference_ms=%.1f action_shape=[24,14]',
                         request_id, info['model_id'], elapsed)
            finally:
                busy.release()

    return Handler


def make_server(address, info, run):
    """No authentication/TLS: bind a trusted LAN interface, not a public endpoint."""
    class Server(ThreadingHTTPServer):
        # server_close must join active requests BEFORE the GPU/distributed context closes.
        daemon_threads = False

    return Server(address, handler(run, info))
