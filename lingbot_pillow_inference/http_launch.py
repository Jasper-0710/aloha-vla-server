"""Configure LingBot and delegate serving to the shared ALOHA HTTP launcher."""
import argparse
import os
from pathlib import Path
import socket


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--backend', choices=('http',), default='http')
    parser.add_argument('--bind', choices=('127.0.0.1',), default='127.0.0.1',
                        help='The standard launcher serves loopback; use the standard SSH tunnel')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--precision', choices=('bf16', 'fp32'), default='bf16')
    parser.add_argument('--num-steps', type=int, default=10)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--memory-fraction', type=float, default=0.9)
    parser.add_argument('--compile', dest='compile_model', action='store_true', default=None,
                        help='Enable Torch compilation (default on for BF16, off for FP32 eager MoE)')
    parser.add_argument('--no-compile', dest='compile_model', action='store_false')
    parser.add_argument('--warmup-prompt', '--prompt', dest='warmup_prompt',
                        help='Warmup only; each HTTP request supplies its own --prompt')
    args = parser.parse_args(argv)
    if args.compile_model is None:
        args.compile_model = args.precision == 'bf16'
    if not (1 <= args.port <= 65535 and 1 <= args.num_steps <= 100
            and args.cpu_threads > 0 and 0 < args.memory_fraction <= 1):
        parser.error('Invalid port, denoising steps, CPU threads or memory fraction')
    # Fail before loading 12+ GB if another service already owns the endpoint.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((args.bind, args.port))
    os.environ.update(LINGBOT_PRECISION=args.precision, LINGBOT_NUM_STEPS=str(args.num_steps),
                      LINGBOT_CPU_THREADS=str(args.cpu_threads),
                      LINGBOT_MEMORY_FRACTION=str(args.memory_fraction),
                      LINGBOT_COMPILE='1' if args.compile_model else '0')
    if args.assets is not None:
        os.environ['LINGBOT_ASSETS'] = str(args.assets.expanduser().resolve())
    if args.warmup_prompt is not None:
        os.environ['LINGBOT_WARMUP_PROMPT'] = args.warmup_prompt
    from aloha_vla_server.__main__ import main as serve
    return serve(['--backend', 'http', '--model-factory',
                  'lingbot_pillow_inference.http_adapter:load_policy',
                  '--checkpoint', str(args.checkpoint), '--device', args.device, '--port', str(args.port)])


if __name__ == '__main__':
    raise SystemExit(main())
