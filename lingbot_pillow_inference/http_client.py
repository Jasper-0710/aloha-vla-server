"""Recorded-data client for aloha.vla.v1; no ROS, Torch or robot imports."""
import base64
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib

import numpy as np

from aloha_vla_server.contracts import (
    ACTION_SPACE, CAMERAS, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, SCHEMA,
    Observation, ProtocolError, parse_http_info, validate_actions, validate_prompt,
)


class Client:
    def __init__(self, endpoint='http://127.0.0.1:8000', *, timeout=30.0, expected_model=None):
        parsed = urllib.parse.urlsplit(endpoint)
        if (parsed.scheme not in ('http', 'https') or not parsed.hostname
                or parsed.path not in ('', '/') or parsed.query or parsed.fragment
                or parsed.username or parsed.password):
            raise ValueError('endpoint must be an HTTP(S) origin, e.g. http://127.0.0.1:8000')
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be finite and positive')
        self.endpoint = endpoint.rstrip('/')
        self.timeout = timeout
        self.expected_model = expected_model
        self.info = None
        # A localhost recording replay should not be routed through HTTP_PROXY.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, body=None):
        request = urllib.request.Request(self.endpoint + path, data=body,
                                         headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                data = response.read(MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            error = exc.read(4096).decode('utf-8', errors='replace')
            raise ProtocolError(f'HTTP {exc.code}: {error}') from exc
        if len(data) > MAX_RESPONSE_BYTES:
            raise ProtocolError('Response exceeds 512 KiB')
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ProtocolError('Expected a JSON response object')
        return value

    def hello(self):
        value = self.request('/v1/info')
        info = parse_http_info(value)
        if self.expected_model is not None and info.model_id != self.expected_model:
            raise ProtocolError('Model identity differs from --expected-model')
        if self.info is not None and self.info.model_id != info.model_id:
            raise ProtocolError('Model changed; restart the client to handshake again')
        if info.action_shape != (50, 14) or info.fps != 50:
            raise ProtocolError('This pillow replay expects 50x14 actions at 50 Hz')
        self.info = info
        return value

    def predict(self, state, frames, *, prompt, source_color='RGB'):
        if source_color != 'RGB':
            raise ValueError('The standard HTTP interface accepts native RGB only')
        state = Observation(state, frames).validate()
        if self.info is None:
            self.hello()
        validate_prompt(prompt, self.info.prompt_required)
        started = time.monotonic()
        images = {name: base64.b64encode(zlib.compress(frames[name].tobytes(order='C'), 1)).decode('ascii')
                  for name in CAMERAS}
        request_id = uuid.uuid4().hex
        body = json.dumps(dict(schema=SCHEMA, request_id=request_id, model_id=self.info.model_id,
                               prompt=prompt, state=state.tolist(), images=images),
                          allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(body) > MAX_REQUEST_BYTES:
            raise ValueError('Request exceeds the standard 4 MiB limit')
        response = self.request('/v1/predict', body)
        for key, expected in dict(schema=SCHEMA, request_id=request_id,
                                  model_id=self.info.model_id, action_space=ACTION_SPACE).items():
            if response.get(key) != expected:
                raise ProtocolError(f'Prediction response {key} mismatch')
        validate_actions(response.get('actions'), self.info.action_shape)
        inference_ms = response.get('inference_ms', 0.0)
        if (type(inference_ms) not in (int, float) or not math.isfinite(inference_ms)
                or inference_ms < 0):
            raise ProtocolError('Invalid inference_ms')
        actions = np.asarray(response['actions'], dtype=np.float32)
        if not np.isfinite(actions).all():
            raise ProtocolError('Actions cannot be represented as finite float32 values')
        return dict(response, actions=actions,
                    round_trip_ms=(time.monotonic() - started) * 1000,
                    image_payload_bytes=len(body))

    def close(self):
        pass
