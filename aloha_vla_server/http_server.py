"""Serve a policy over the aloha.vla.v1 HTTP observation and action contract."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import time

import numpy as np

from .contracts import (
    ACTION_SPACE, CAMERAS, MAX_REQUEST_BYTES, SCHEMA, Observation,
    decode_image, validate_actions, validate_prompt,
)

log = logging.getLogger(__name__)


def make_server(address, info, infer):
    """Serve infer(state, images, prompt) -> action chunk in the declared action space."""
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10.0)
            super().setup()

        def reply(self, status, value):
            data = json.dumps(value, ensure_ascii=False, allow_nan=False,
                              separators=(',', ':')).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == '/v1/info':
                self.reply(200, info.as_dict())
            else:
                self.reply(404, {'error': 'Unknown route'})

        def do_POST(self):
            if self.path != '/v1/predict':
                self.reply(404, {'error': 'Unknown route'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_REQUEST_BYTES:
                    raise ValueError('Invalid request size')
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError('Incomplete request body')
                body = json.loads(data)
                if not isinstance(body, dict) or body.get('schema') != SCHEMA:
                    raise ValueError('Invalid request schema')
                if body.get('model_id') != info.model_id:
                    self.reply(409, {'error': 'Model identity changed'})
                    return
                request_id, prompt = body.get('request_id'), body.get('prompt')
                if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
                    raise ValueError('Invalid request_id')
                validate_prompt(prompt, info.prompt_required)
                images = body.get('images')
                if not isinstance(images, dict) or set(images) != set(CAMERAS):
                    raise ValueError('Invalid camera keys')
                observation = Observation(body.get('state'), {name: decode_image(images[name]) for name in CAMERAS})
                state = observation.validate()
            except (ValueError, RuntimeError, TypeError, OverflowError) as exc:
                self.reply(400, {'error': str(exc)})
                return
            start = time.monotonic()
            try:
                actions = np.asarray(infer(state, observation.images, prompt)).tolist()
                validate_actions(actions, info.action_shape)
            except Exception:
                log.exception('Inference failed for request %r', request_id)
                self.reply(500, {'error': 'Model inference failed or returned an invalid action chunk'})
                return
            self.reply(200, {
                'schema': SCHEMA, 'request_id': request_id, 'model_id': info.model_id,
                'action_space': ACTION_SPACE, 'actions': actions,
                'inference_ms': (time.monotonic() - start) * 1000.0,
            })

    return HTTPServer(address, Handler)
