"""ACT TCP serving for native or negotiated lossless prepared frames."""

import socket
import socketserver
import time

import numpy as np

from . import act_wire
from .act_prepared_images import decode_frames
from .contracts import CAMERAS, IMAGE_SHAPE, MAX_RESPONSE_BYTES, ProtocolError


def compute_tcp(policy, metadata, payload):
    request_id = metadata.get('request_id')
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
        raise ProtocolError('Invalid request_id')
    response = dict(schema=1, request_id=request_id, identity=policy.identity)
    if metadata.get('kind') == 'hello' and not payload:
        return response
    if metadata.get('kind') != 'predict':
        raise ProtocolError('Expected hello or predict')
    source_color = metadata.get('source_color')
    if source_color not in ('RGB', 'BGR'):
        raise ProtocolError('Expected explicit RGB or BGR source_color')
    state = np.asarray(metadata.get('state'), dtype=np.float32)
    capture = metadata.get('capture_fields')
    if capture is not None and (not isinstance(capture, dict)
                                or not np.array_equal(state, np.asarray(capture.get('qpos'), dtype=np.float32))):
        raise ProtocolError('Request state differs from the captured observation')
    prepared = 'image_transport' in metadata
    if prepared:
        contract = policy.identity.get('prepared_image_transport')
        if contract is None or contract != metadata['image_transport']:
            raise ProtocolError('Prepared image transport does not match the checkpoint')
        frames = decode_frames(payload, metadata.get('image_codec'))
        source_color = 'RGB'  # The transport profile specifies the wire color order.
    else:
        if len(payload) != act_wire.NATIVE_BUNDLE_BYTES or metadata.get('image_codec', 'raw') != 'raw':
            raise ProtocolError('Expected three native camera frames')
        frames = np.frombuffer(payload, np.uint8).reshape(len(CAMERAS), *IMAGE_SHAPE)
    began = time.monotonic()
    actions = policy.infer(state, dict(zip(CAMERAS, frames)), source_color=source_color, prepared=prepared)
    return dict(response, actions=actions.tolist(), inference_ms=(time.monotonic() - began) * 1000)


def make_tcp_server(address, policy):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            metadata = {}
            try:
                metadata, payload = act_wire.receive_packet(self.request, deadline=time.monotonic() + 3)
                response = compute_tcp(policy, metadata, payload)
            except (OSError, RuntimeError, ValueError, TypeError, OverflowError) as exc:
                response = dict(schema=1, request_id=metadata.get('request_id'), error=str(exc))
            try:
                act_wire.send_packet(self.request, response, deadline=time.monotonic() + 3,
                                     max_json=MAX_RESPONSE_BYTES)
            except OSError:
                pass  # The client can time out while the GPU is computing.

    class Server(socketserver.TCPServer):
        allow_reuse_address = True

    return Server(address, Handler)
