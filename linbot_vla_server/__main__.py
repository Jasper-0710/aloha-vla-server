"""Serve LingBot pickup, place, the original three-camera policy, or a video-only demo."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys

from aloha_vla_server.http_server import make_server as make_plain_server
from lingbot_pillow_inference.http_adapter import Policy
from lingbot_pillow_inference.model import PROMPT, PillowPolicy
from .model import ARM_SEEDS, DEFAULT_ACTION_LOWPASS_ALPHA, GuidedCore, GuidedPolicy, guided_assets, lowpass_alpha
from .pickup_trace import open_trace
from .scene import HintLayout, POINT_MODES, Scene
from .server import DemoVideo, make_server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path,
                        help='global_step_N[/hf_ckpt] or hf_ckpt_N[_place|_release][_one_box|_reference_panel|_native]')
    source.add_argument('--demo', type=Path, help='Preview cam_high.mp4 or its directory, without model or robot')
    parser.add_argument('--mode', choices=['pickup', 'place', 'plain'], default='pickup')
    logs = parser.add_mutually_exclusive_group()
    logs.add_argument('--trace-dir', type=Path, help='Prediction JSONL directory (default: logs/<mode>)')
    logs.add_argument('--no-trace', action='store_true', help='Disable prediction logs')
    parser.add_argument('--hint-layout', choices=[layout.value for layout in HintLayout],
                        help='Pickup/place head view: reference_panel (default) or native')
    parser.add_argument('--release-point-mode', choices=POINT_MODES,
                        help='Place blue point timing (default: training manifest or persistent)')
    parser.add_argument('--action-lowpass-alpha', type=lowpass_alpha, metavar='(0,1]',
                        help=f'Arm smoothing within each chunk (default {DEFAULT_ACTION_LOWPASS_ALPHA}, '
                             'smaller is smoother, 1 disables)')
    parser.add_argument('--arm-seed', choices=ARM_SEEDS,
                        help='Arm low-pass start: first (default) or guarded median of five predictions')
    parser.add_argument('--gripper-median3', action='store_true',
                        help='Median-filter interior gripper targets over three frames (default off)')
    parser.add_argument('--assets', type=Path, help='inference_assets or the matching pickup/release dataset export')
    parser.add_argument('--tokenizer', type=Path, help='Qwen3-VL-4B-Instruct directory for pickup/place')
    parser.add_argument('--prompt', '--warmup-prompt', help='Default pickup/place instruction or plain warmup text')
    parser.add_argument('--bind', default='127.0.0.1', choices=['127.0.0.1'])
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--num-steps', type=int, default=10)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--memory-fraction', type=float, default=0.9)
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    guided = args.mode != 'plain'
    if not guided and (args.demo or args.tokenizer or args.hint_layout):
        parser.error('--demo, --tokenizer and --hint-layout are for pickup/place only')
    if args.mode != 'place' and args.release_point_mode:
        parser.error('--release-point-mode is for place only')
    if args.action_lowpass_alpha is None:
        args.action_lowpass_alpha = DEFAULT_ACTION_LOWPASS_ALPHA
    elif args.mode == 'plain' or args.demo:
        parser.error('--action-lowpass-alpha is for pickup/place inference only')
    if (args.arm_seed or args.gripper_median3) and (args.mode == 'plain' or args.demo):
        parser.error('--arm-seed and --gripper-median3 are for pickup/place inference only')
    if args.arm_seed == 'guarded-median5' and args.action_lowpass_alpha == 1:
        parser.error('--arm-seed guarded-median5 requires --action-lowpass-alpha < 1')
    if not (1 <= args.port <= 65535 and 1 <= args.num_steps <= 100 and args.cpu_threads > 0
            and 0 < args.memory_fraction <= 1):
        parser.error('Invalid port, step count, CPU threads or GPU memory fraction')
    address = (args.bind, args.port)
    layout = HintLayout(args.hint_layout or HintLayout.REFERENCE_PANEL)
    with ExitStack() as stack:
        if args.demo:
            demo = DemoVideo(args.demo.expanduser())
            stack.callback(demo.close)
            scene = Scene(args.prompt, mode=args.mode, hint_layout=layout, release_point_mode=args.release_point_mode)
            server = make_server(address, scene, demo=demo)
            print('DEMO ONLY · 仅预览，不加载权重、不返回动作', flush=True)
        else:
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
            assets, default_prompt = args.assets, PROMPT
            if guided:
                assets, default_prompt, point_mode = stack.enter_context(
                    guided_assets(args.checkpoint, assets, args.tokenizer, mode=args.mode, hint_layout=layout,
                                  release_point_mode=args.release_point_mode))
            import torch
            torch.set_num_threads(args.cpu_threads)
            prompt = args.prompt or default_prompt
            options = dict(device=args.device, assets=assets, prompt=prompt, num_steps=args.num_steps,
                           precision=args.precision, memory_fraction=args.memory_fraction,
                           compile_model=args.compile if args.compile is not None else args.precision == 'bf16')
            if guided:
                scene = Scene(prompt, mode=args.mode, hint_layout=layout, release_point_mode=point_mode)
                core = GuidedCore(args.checkpoint, hint_layout=layout, **options)
                policy = GuidedPolicy(core, scene,
                                      action_lowpass_alpha=args.action_lowpass_alpha,
                                      arm_seed=args.arm_seed or 'first', gripper_median3=args.gripper_median3)
            else:
                policy = Policy(PillowPolicy(args.checkpoint, **options))
            policy.warmup()
            if guided:
                trace = None if args.no_trace else open_trace(
                    stack, args.trace_dir, 'server', model_id=policy.info.model_id, fps=policy.info.fps,
                    checkpoint=args.checkpoint.name, **scene.settings, precision=args.precision,
                    num_steps=args.num_steps, **policy.filter_settings)
                print(f'{args.mode.title()} filters', json.dumps(policy.filter_settings), flush=True)
                server = make_server(address, policy.scene, policy=policy, trace=trace)
            else:
                server = make_plain_server(address, policy.info, policy.infer)
            print(json.dumps(policy.info.as_dict(), ensure_ascii=False), flush=True)
            print(f'ALOHA VLA READY http {args.bind}:{args.port} ({args.mode})', flush=True)
        with server:
            if guided:
                if not args.demo:
                    action = '点击放置点' if args.mode == 'place' else '拖框选择物体'
                    print(f'可在 RECAP 客户端实时顶视图{action}，确认后按 S。', flush=True)
                print(f'服务端预览  http://{args.bind}:{args.port}/  {json.dumps(scene.settings)}', flush=True)
            server.serve_forever(poll_interval=0.2)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        sys.exit(f'linbot_vla_server: {exc}')
