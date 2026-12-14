"""Local GPU inference service; imports no ROS, driver or arm initialization code."""

import argparse
import json
import socket
import time
import socketserver
import zlib

import numpy as np

from .model import CAMERAS, PROMPT, PillowPolicy
from .ros_camera import ROS_CAPTURE_KIND, validate_ros_capture_payload
from .wire import IMAGE_BYTES, ProtocolError, receive_packet, send_packet


def compute_request(policy, metadata, payload, viewer=None, action_monitor=None):
    kind = metadata.get("kind")
    request_id = metadata.get("request_id")
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
        raise ProtocolError("Invalid request id")
    common = dict(
        schema=1,
        request_id=request_id,
        identity=dict(
            policy.identity,
            supported_capture_kinds=["standard_capture.v1", ROS_CAPTURE_KIND],
            native_lossless_transport=["raw", "zlib"],
        ),
    )
    if kind == "hello" and not payload:
        return common
    if "image_transport" in metadata:
        raise ProtocolError("LingBot requires native camera frames; Pi0.5 prepared images are incompatible")
    if kind != "predict" or not 0 < len(payload) <= IMAGE_BYTES:
        raise ProtocolError("Expected a complete native image bundle")
    source_color = metadata.get("source_color")
    if source_color not in ("RGB", "BGR"):
        raise ProtocolError("Source color must be explicitly RGB or BGR")
    state = np.asarray(metadata.get("state"), dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ProtocolError("Expected 14 finite state values")
    capture = metadata.get("capture_fields")
    if capture is not None:
        if not isinstance(capture, dict):
            raise ProtocolError("Invalid observation metadata")
        if capture.get("capture_kind") == ROS_CAPTURE_KIND:
            validate_ros_capture_payload(capture)
            if source_color != "RGB":
                raise ProtocolError("The legacy ROS recorder adapter must send RGB")
        elif "capture_kind" in capture:
            raise ProtocolError("Unsupported observation source")
        else:
            from contracts.standard_capture import validate_capture_payload

            # Standard shared frames keep their original timing contract. ROS
            # publication/receipt clocks are never passed to that validator.
            names = list(capture.get("camera_observation", {}).get("cameras", {}))
            if len(names) != 3:
                raise ProtocolError("Incomplete standard observation metadata")
            validate_capture_payload(capture, names)
        if not np.array_equal(state, np.asarray(capture["qpos"], dtype=np.float32)):
            raise ProtocolError(
                "Wire state belongs to a different captured observation"
            )
    decode_started = time.monotonic()
    codec = metadata.get("image_codec", "raw")
    if codec == "zlib":
        decoder = zlib.decompressobj()
        try:
            payload = decoder.decompress(payload, IMAGE_BYTES + 1)
        except zlib.error as error:
            raise ProtocolError("Invalid compressed image bundle") from error
        if len(payload) != IMAGE_BYTES or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
            raise ProtocolError("Compressed image bundle has invalid length or trailing data")
    elif codec != "raw" or len(payload) != IMAGE_BYTES:
        raise ProtocolError("Expected a complete native image bundle")
    images = np.frombuffer(payload, np.uint8).reshape(3, 480, 640, 3)
    result_frames, model_color = dict(zip(CAMERAS, images)), source_color
    decode_ms = (time.monotonic() - decode_started) * 1000
    seed = metadata.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ProtocolError("seed must be an integer in [0, 2**32)")
    result = policy.infer(state, result_frames, model_color, seed=seed)
    if viewer is not None:
        try:
            viewer.submit(result_frames, model_color)
        except Exception as exc:
            # A preview failure cannot replace a valid prediction or change its targets.
            print(f"CAMERA VIEWER WARNING: {type(exc).__name__}: {exc}", flush=True)
    if action_monitor is not None:
        try:
            # Observers only receive owned copies, never the response or policy arrays.
            action_monitor.submit(
                state.copy(),
                result["actions"].copy(),
                dict(
                    request_id=request_id,
                    identity=dict(policy.identity),
                    inference_ms=float(result["inference_ms"]),
                ),
            )
        except Exception as exc:
            print(
                f"RAW ACTION MONITOR WARNING: {type(exc).__name__}: {exc}", flush=True
            )
    actions = np.asarray(result["actions"])
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise ProtocolError("Model returned an invalid absolute action chunk")
    return dict(
        common,
        actions=actions.tolist(),
        inference_ms=result["inference_ms"],
        preprocess_ms=result.get("preprocess_ms", 0.0),
        sampling_ms=result.get("sampling_ms", 0.0),
        image_decode_ms=decode_ms,
    )


def make_server(address, policy, viewer=None, action_monitor=None):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(2.0)
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            metadata = {}
            try:
                metadata, payload = receive_packet(self.request)
                response = compute_request(
                    policy, metadata, payload, viewer, action_monitor
                )
                send_packet(self.request, response)
            except Exception as exc:
                try:
                    send_packet(
                        self.request,
                        dict(
                            schema=1,
                            request_id=metadata.get("request_id"),
                            error=f"{type(exc).__name__}: {exc}",
                        ),
                    )
                except OSError:
                    pass

    class Server(socketserver.TCPServer):
        allow_reuse_address = True

    return Server(address, Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Completed global_step_N/hf_ckpt directory (full LingBot weights)",
    )
    parser.add_argument("--assets", help="Deployment assets directory")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--compile", action="store_true", dest="compile_model", default=True)
    parser.add_argument("--no-compile", action="store_false", dest="compile_model")
    parser.add_argument("--memory-fraction", type=float, default=0.9)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument(
        "--num-steps",
        type=int,
        default=10,
        help="Flow denoising steps, unrelated to training steps",
    )
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--action-viewer", action="store_true")
    parser.add_argument("--action-log-dir")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    import torch
    torch.set_num_threads(args.cpu_threads)
    if not 1 <= args.port <= 65535:
        parser.error(
            "Port must be 1..65535"
        )
    # Detect an occupied ACT port before loading several GiB of parameters.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((args.bind, args.port))
    print("Loading LingBot-VLA 2.0 checkpoint and checking inference identity...", flush=True)
    policy = PillowPolicy(
        args.checkpoint,
        assets=args.assets,
        precision=args.precision,
        compile_model=args.compile_model,
        memory_fraction=args.memory_fraction,
        prompt=args.prompt,
        num_steps=args.num_steps,
    )
    print(
        "Checkpoint loaded; warming up three predictions. The first may compile CUDA/Triton kernels.",
        flush=True,
    )
    report = policy.smoke(3)
    print(json.dumps(report, indent=2), flush=True)
    from .dependencies import flash_root

    flash_root()
    from contracts import capture_gc

    capture_gc.pause_for_stream()
    if report["warm_median_ms"] > 300:
        print(
            "LATENCY: warm model computation exceeds the original 0.3s robot deadline. "
            "Measure end-to-end latency in read-only mode before choosing explicit node timeouts.",
            flush=True,
        )
    viewer = action_monitor = None
    try:
        if args.viewer:
            from .viewer import CameraViewer

            viewer = CameraViewer()
        if args.action_viewer or args.action_log_dir:
            from .action_viewer import RawActionMonitor

            action_monitor = RawActionMonitor(
                show_window=args.action_viewer, log_dir=args.action_log_dir
            )
        with make_server(
            (args.bind, args.port), policy, viewer, action_monitor
        ) as server:
            print(
                f"LINGBOT V2 READY {args.bind}:{args.port}; step={policy.identity['step']}; no robot commands.",
                flush=True,
            )
            try:
                server.serve_forever(poll_interval=0.1)
            except KeyboardInterrupt:
                pass
    finally:
        if viewer is not None:
            viewer.close()
        if action_monitor is not None:
            action_monitor.close()
        capture_gc.collect_idle()


if __name__ == "__main__":
    main()
