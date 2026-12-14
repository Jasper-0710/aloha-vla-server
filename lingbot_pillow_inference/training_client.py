"""Call the standard HTTP service with recorded training observations; no ROS or commands."""
import argparse
from datetime import datetime
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .model import CAMERAS, NATIVE_SHAPE, PROJECT, PROMPT
from .wire import Client

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]


def load_episode(dataset, episode):
    import pyarrow.parquet as pq
    dataset = Path(dataset).expanduser().resolve()
    info = json.loads((dataset / "meta/info.json").read_text())
    if info["codebase_version"] == "v2.1":
        file = dataset / info["data_path"].format(
            episode_chunk=episode // info["chunks_size"], episode_index=episode)
        table = pq.read_table(file)
    elif info["codebase_version"] == "v3.0":
        records = []
        for file in sorted((dataset / "meta/episodes").glob("**/*.parquet")):
            records.extend(pq.read_table(file, filters=[("episode_index", "=", episode)]).to_pylist())
        if len(records) != 1:
            raise ValueError(f"Expected one metadata record for episode {episode}")
        record = records[0]
        file = dataset / info["data_path"].format(
            chunk_index=record["data/chunk_index"], file_index=record["data/file_index"])
        table = pq.read_table(file, filters=[("episode_index", "=", episode)])
        if len(table) != record["length"]:
            raise ValueError("Episode spans files or is incomplete; this client requires a complete episode")
    else:
        raise ValueError("Expected LeRobot v2.1 or v3.0")
    if not len(table) or set(table["episode_index"].to_pylist()) != {episode}:
        raise ValueError("Wrong or empty episode")
    if table["frame_index"].to_pylist() != list(range(len(table))):
        raise ValueError("Recorded frame order is invalid")
    if info["fps"] != 50:
        raise ValueError("This ALOHA checkpoint expects the recorded 50 Hz convention")
    return table, info


def frames_from_row(row):
    frames = {}
    for name in CAMERAS:
        value = row["observation.images." + name]
        if not isinstance(value, dict) or not value.get("bytes"):
            raise ValueError("Expected inline recorded image bytes")
        with Image.open(io.BytesIO(value["bytes"])) as image:
            pixels = np.asarray(image.convert("RGB")).copy()
        if pixels.shape != NATIVE_SHAPE:
            raise ValueError(f"{name}: source frame is not native 480x640 RGB")
        frames[name] = pixels
    return frames


def reference_chunk(actions, start):
    indices = np.minimum(np.arange(50) + start, len(actions) - 1)
    valid = np.arange(50) + start < len(actions)
    return actions[indices], valid


def main(argv=None):
    server_data = PROJECT.parent / "lingbot-vla-v2/data/lerobot/local/aloha_flip_pillow_all_v1"
    default_data = server_data if server_data.exists() else PROJECT.parent / "flip_150"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("http", "tcp"), default="http")
    parser.add_argument("--endpoint", help="Standard HTTP origin; default http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int)
    parser.add_argument("--dataset", type=Path, default=default_data)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--whole-episode", action="store_true")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--expected-step", type=int)
    parser.add_argument("--prompt", "--expected-prompt", dest="prompt", default=PROMPT)
    parser.add_argument("--expected-model")
    parser.add_argument("--seed", type=int, help="Legacy TCP only; HTTP has no seed field")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if args.backend == "http" and args.seed is not None:
        parser.error("The standard HTTP protocol has no seed field; omit --seed")
    if args.backend == "tcp" and (args.endpoint or args.expected_model):
        parser.error("--endpoint and --expected-model require --backend http")
    if args.endpoint and (args.host != "127.0.0.1" or args.port is not None):
        parser.error("Use either --endpoint or --host/--port")
    if args.episode < 0 or args.frame < 0 or args.max_requests is not None and args.max_requests < 1:
        parser.error("episode/frame must be nonnegative; max-requests must be positive")
    table, info = load_episode(args.dataset, args.episode)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if actions.shape != (len(table), 14) or not np.isfinite(actions).all():
        raise ValueError("Expected 14-dimensional finite recorded action targets")
    if args.frame >= len(table):
        raise ValueError("frame is outside the episode")
    directory = args.output_dir or PROJECT / "logs/training_replay" / datetime.now().strftime("%Y%m%d_%H%M%S")
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Use a new or empty output directory")
    directory.mkdir(parents=True, exist_ok=True)
    if args.backend == "http":
        from .http_client import Client as HttpClient
        endpoint = args.endpoint or f"http://{args.host}:{args.port or 8000}"
        client = HttpClient(endpoint, timeout=args.timeout, expected_model=args.expected_model)
    else:
        client = Client(args.host, args.port or 8765, args.timeout)
    started = time.monotonic()
    predictions, references, timestamps, requests = [], [], [], []
    try:
        identity = client.hello()
        if args.expected_step is not None and identity["step"] != args.expected_step:
            raise ValueError(f"Expected step {args.expected_step}, got {identity['step']}")
        if args.backend == "tcp" and identity["prompt"] != args.prompt:
            raise ValueError("Server task prompt differs from the expected training task")
        print(json.dumps({"server": identity, "dataset": str(args.dataset), "episode": args.episode}, indent=2), flush=True)
        starts = list(range(args.frame, len(table), 50)) if args.whole_episode else [args.frame]
        if args.max_requests is not None:
            starts = starts[:args.max_requests]
        for number, start in enumerate(starts):
            row = table.slice(start, 1).to_pylist()[0]
            state = np.asarray(row["observation.state"], dtype=np.float32)
            frames = frames_from_row(row)
            seed = None
            if args.backend == "http":
                result = client.predict(state, frames, source_color="RGB", prompt=args.prompt)
            else:
                seed = ((args.seed if args.seed is not None else 42) + number) % 2**32
                result = client.predict(state, frames, source_color="RGB", seed=seed)
            reference, valid = reference_chunk(actions, start)
            prediction = result["actions"].astype(np.float32)
            predictions.append(prediction[valid])
            references.append(reference[valid])
            timestamps.append((np.arange(int(valid.sum())) + start) / 50.0)
            record = {"frame": start, "valid_actions": int(valid.sum()), "seed": seed,
                      "inference_ms": result["inference_ms"], "round_trip_ms": result["round_trip_ms"],
                      "preprocess_ms": result.get("preprocess_ms", 0.0),
                      "sampling_ms": result.get("sampling_ms", 0.0),
                      "request_id": result["request_id"], "image_payload_bytes": result["image_payload_bytes"]}
            np.savez_compressed(directory / f"chunk_{start:06d}.npz", state=state,
                                prediction=prediction, reference=reference, valid=valid,
                                **{name: frames[name] for name in CAMERAS})
            requests.append(record)
            print(json.dumps(record), flush=True)
            if args.realtime:
                # Recorded observations remain the input; this only simulates action consumption timing.
                time.sleep(int(valid.sum()) / 50.0)
    finally:
        client.close()
    predicted, reference = np.concatenate(predictions), np.concatenate(references)
    error = predicted.astype(np.float64) - reference
    mae = np.abs(error).mean(axis=0)
    mse = np.square(error).mean(axis=0)
    latency = np.asarray([r["round_trip_ms"] for r in requests])
    model_latency = np.asarray([r["inference_ms"] for r in requests])
    summary = {"identity": identity, "backend": args.backend, "prompt": args.prompt,
               "dataset": str(args.dataset.resolve()), "episode": args.episode,
               "requests": len(requests), "compared_frames": len(predicted),
               "joint_mae_recorded_units": float(mae[ARM].mean()),
               "joint_rmse_recorded_units": float(np.sqrt(mse[ARM].mean())),
               "gripper_mae_recorded_units": float(mae[GRIP].mean()),
               "gripper_rmse_recorded_units": float(np.sqrt(mse[GRIP].mean())),
               "per_dimension_mae": mae.tolist(), "per_dimension_rmse": np.sqrt(mse).tolist(),
               "round_trip_ms": {"median": float(np.median(latency)), "p95": float(np.percentile(latency,95)), "max": float(latency.max())},
               "model_ms": {"median": float(np.median(model_latency)), "p95": float(np.percentile(model_latency,95)), "max": float(model_latency.max())},
               "wall_seconds": time.monotonic() - started, "realtime_consumption": args.realtime,
               "robot_commands": 0, "scope": "open-loop replay of training observations; not validation loss or closed-loop success"}
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    (directory / "requests.jsonl").write_text("".join(json.dumps(x) + "\n" for x in requests))
    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(7,2,figsize=(14,17),sharex=True)
        times = np.concatenate(timestamps)
        for column, arm in enumerate(("left", "right")):
            for joint in range(7):
                dimension=column*7+joint; ax=axes[joint,column]
                ax.plot(times,reference[:,dimension],label="recorded",linewidth=1)
                ax.plot(times,predicted[:,dimension],label="predicted",linewidth=1,alpha=.8)
                ax.set_ylabel(f"{arm} {JOINTS[joint]}")
                ax.grid(alpha=.25)
        axes[0,0].legend(loc="best")
        axes[-1,0].set_xlabel("Recorded episode time (s)")
        axes[-1,1].set_xlabel("Recorded episode time (s)")
        fig.suptitle(f"LingBot-VLA 2.0 step {identity['step']} | training episode {args.episode}\nRecorded observations; absolute targets in recorded units")
        fig.tight_layout(rect=(0,0,1,.96))
        fig.savefig(directory/"actions.png",dpi=130)
        plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Results: {directory}", flush=True)


if __name__ == "__main__":
    main()
