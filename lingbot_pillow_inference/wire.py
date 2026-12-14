"""Bounded JSON + lossless uint8 RPC over the supplied SSH reverse tunnel."""

import json
import math
import socket
import struct
import threading
import time
import uuid
import zlib

import numpy as np

from .model import ACTION_SPACE, CAMERAS, IMAGE_PREPROCESSING

PREFIX = struct.Struct("!II")
MAX_JSON = 128 * 1024
IMAGE_BYTES = 3 * 480 * 640 * 3


class ProtocolError(RuntimeError):
    pass


def _deadline(sock, deadline):
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Inference request exceeded its total deadline")
        sock.settimeout(remaining)


def _exact(sock, count, deadline=None):
    parts = bytearray(count)
    view = memoryview(parts)
    offset = 0
    while offset < count:
        _deadline(sock, deadline)
        size = sock.recv_into(view[offset:])
        if not size:
            raise ProtocolError(
                "Inference connection closed before the response was complete"
            )
        offset += size
    return bytes(parts)


def send_packet(sock, metadata, payload=b"", *, deadline=None):
    blob = json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(blob) > MAX_JSON or len(payload) > IMAGE_BYTES:
        raise ProtocolError("Packet exceeds protocol bounds")
    for part in (PREFIX.pack(len(blob), len(payload)), blob, payload):
        if part:
            _deadline(sock, deadline)
            sock.sendall(part)


def receive_packet(sock, *, deadline=None):
    meta_size, payload_size = PREFIX.unpack(_exact(sock, PREFIX.size, deadline))
    if not 0 < meta_size <= MAX_JSON or payload_size > IMAGE_BYTES:
        raise ProtocolError("Invalid packet length")
    try:
        metadata = json.loads(_exact(sock, meta_size, deadline))
    except (ValueError, UnicodeError) as exc:
        raise ProtocolError("Invalid JSON packet") from exc
    if not isinstance(metadata, dict) or metadata.get("schema") != 1:
        raise ProtocolError("Unsupported protocol schema")
    return metadata, _exact(sock, payload_size, deadline)


def check_identity(
    identity, expected_checkpoint_sha256=None, expected_policy_sha256=None
):
    if not isinstance(identity, dict):
        raise ProtocolError("Missing inference checkpoint identity")
    for key in ("checkpoint_sha256", "policy_sha256"):
        value = identity.get(key)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ProtocolError("Invalid LingBot-VLA 2.0 model digest")
    if (
        expected_checkpoint_sha256 is not None
        and identity["checkpoint_sha256"] != expected_checkpoint_sha256
    ):
        raise ProtocolError(
            "Inference checkpoint changed after startup; exit and restart the robot node to switch models"
        )
    if (
        expected_policy_sha256 is not None
        and identity["policy_sha256"] != expected_policy_sha256
    ):
        raise ProtocolError(
            "LingBot-VLA 2.0 checkpoint, prompt or sampling configuration changed after startup"
        )
    expected = dict(
        model_family="lingbot_v2",
        protocol="aloha_lingbot_v2_tcp.v1",
        camera_names=list(CAMERAS),
        native_shape=[480, 640, 3],
        action_shape=[50, 14],
        fps=50,
        
        rtc=False,
        base_action=False,
        model_image_shape=[256, 256, 3],
        action_space=ACTION_SPACE,
        adapt_to_pi=False,
        absolute_joint_output=True,
        normalization="training_meanstd",
        image_preprocessing=IMAGE_PREPROCESSING,
        source_live_deployment_ready=False,
    )
    if identity.get("precision") not in ("bf16", "fp32") or any(identity.get(k) != v for k, v in expected.items()):
        raise ProtocolError("Inference server does not serve the LingBot-VLA 2.0 pillow contract")
    if type(identity.get("delta_joint_training")) is not bool:
        raise ProtocolError("Invalid training action representation")
    if type(identity.get("step")) is not int or identity["step"] < 0:
        raise ProtocolError("Invalid checkpoint step")


class Client:
    def __init__(
        self,
        host="127.0.0.1",
        port=8765,
        timeout=0.3,
        image_transport="native_zlib",
        *,
        expected_checkpoint_sha256=None,
        expected_policy_sha256=None,
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Invalid RPC timeout")
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("Invalid RPC port")
        if image_transport not in ("native", "native_zlib"):
            raise ValueError("Invalid image transport")
        self.image_transport = image_transport
        self.expected_checkpoint_sha256 = expected_checkpoint_sha256
        self.expected_policy_sha256 = expected_policy_sha256
        self.address, self.timeout = (host, port), timeout
        self._lock = threading.Lock()
        self._socket = None
        self._closed = False

    def _call(self, metadata, payload=b""):
        with self._lock:
            if self._closed:
                raise ProtocolError("Inference request was cancelled")
        deadline = time.monotonic() + self.timeout
        sock = socket.create_connection(self.address, timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.timeout)
        with self._lock:
            if self._closed:
                sock.close()
                raise ProtocolError("Inference request was cancelled")
            self._socket = sock
        try:
            send_packet(sock, metadata, payload, deadline=deadline)
            response, body = receive_packet(sock, deadline=deadline)
            if body:
                raise ProtocolError("Unexpected response body")
            if response.get("error"):
                raise ProtocolError(str(response["error"]))
            if response.get("request_id") != metadata["request_id"]:
                raise ProtocolError("Response belongs to another observation")
            check_identity(
                response.get("identity"),
                self.expected_checkpoint_sha256,
                self.expected_policy_sha256,
            )
            with self._lock:
                if self.expected_policy_sha256 is None:
                    self.expected_policy_sha256 = response["identity"]["policy_sha256"]
                    self.expected_checkpoint_sha256 = response["identity"][
                        "checkpoint_sha256"
                    ]
            return response
        finally:
            with self._lock:
                if self._socket is sock:
                    self._socket = None
            sock.close()

    def hello(self):
        identity = self._call(
            dict(schema=1, kind="hello", request_id=uuid.uuid4().hex)
        )["identity"]
        if self.image_transport == "native_zlib" and "zlib" not in identity.get("native_lossless_transport", []):
            raise ProtocolError("Updated LingBot server with lossless native transport is required")
        return identity

    def predict(self, state, frames, *, source_color, capture_fields=None, seed=None):
        start = time.monotonic()
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ProtocolError("Invalid state")
        if set(frames) != set(CAMERAS) or source_color not in ("RGB", "BGR"):
            raise ProtocolError("Invalid image contract")
        arrays = []
        for name in CAMERAS:
            frame = np.asarray(frames[name])
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ProtocolError(f"{name}: send native lossless uint8 480x640x3")
            arrays.append(np.ascontiguousarray(frame).tobytes())
        capture = None
        if capture_fields is not None:
            capture = dict(capture_fields)
            for name in ("qpos", "qvel"):
                capture[name] = np.asarray(capture[name]).tolist()
        metadata = dict(
            schema=1,
            kind="predict",
            request_id=uuid.uuid4().hex,
            state=state.tolist(),
            source_color=source_color,
            capture_fields=capture,
        )
        if seed is not None:
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ProtocolError("seed must be an integer in [0, 2**32)")
            metadata["seed"] = seed
        encoding_started = time.monotonic()
        payload, codec = b"".join(arrays), "raw"
        if self.image_transport == "native_zlib":
            compressed = zlib.compress(payload, level=1)
            if len(compressed) < len(payload):
                payload, codec = compressed, "zlib"
        metadata["image_codec"] = codec
        encode_ms = (time.monotonic() - encoding_started) * 1000
        result = self._call(metadata, payload)
        actions = np.asarray(result.get("actions"), dtype=np.float64)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise ProtocolError("Expected a finite complete 50x14 action chunk")
        result["actions"] = actions
        result["round_trip_ms"] = 1000 * (time.monotonic() - start)
        result["image_transport"] = self.image_transport
        result["image_codec"] = codec
        result["image_payload_bytes"] = len(payload)
        result["image_encode_ms"] = encode_ms
        return result

    def close(self):
        with self._lock:
            self._closed = True
            sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
