"""Bounded framing compatible with the original pillow_inference ACT TCP service."""

import json
import struct
import time

from .contracts import CAMERAS, IMAGE_BYTES, ProtocolError

PREFIX = struct.Struct('!II')
MAX_REQUEST_JSON = 128 * 1024
NATIVE_BUNDLE_BYTES = len(CAMERAS) * IMAGE_BYTES


def _set_timeout(sock, deadline):
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('ACT TCP request exceeded its total deadline')
        sock.settimeout(remaining)


def _receive_exact(sock, count, deadline):
    data = bytearray(count)
    view = memoryview(data)
    offset = 0
    while offset < count:
        _set_timeout(sock, deadline)
        received = sock.recv_into(view[offset:])
        if not received:
            raise ProtocolError('ACT TCP connection closed before the packet was complete')
        offset += received
    return bytes(data)


def receive_packet(sock, *, deadline=None, max_json=MAX_REQUEST_JSON):
    json_size, image_size = PREFIX.unpack(_receive_exact(sock, PREFIX.size, deadline))
    if not 0 < json_size <= max_json or image_size > NATIVE_BUNDLE_BYTES:
        raise ProtocolError('Invalid ACT TCP packet length')
    try:
        metadata = json.loads(_receive_exact(sock, json_size, deadline))
    except (ValueError, UnicodeError) as exc:
        raise ProtocolError('Invalid ACT TCP JSON packet') from exc
    if not isinstance(metadata, dict) or metadata.get('schema') != 1:
        raise ProtocolError('Unsupported ACT TCP protocol schema')
    return metadata, _receive_exact(sock, image_size, deadline)


def send_packet(sock, metadata, payload=b'', *, deadline=None, max_json=MAX_REQUEST_JSON):
    data = json.dumps(metadata, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(data) > max_json or len(payload) > NATIVE_BUNDLE_BYTES:
        raise ProtocolError('ACT TCP packet exceeds protocol bounds')
    for part in (PREFIX.pack(len(data), len(payload)), data, payload):
        if part:
            _set_timeout(sock, deadline)
            sock.sendall(part)
