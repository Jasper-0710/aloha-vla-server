"""Load a policy once and serve predictions for ALOHA observations."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys

from .contracts import parse_http_info
from .http_server import make_server as make_http_server


def load_factory(spec):
    module, separator, name = spec.partition(':')
    if not separator or not module or not name:
        raise ValueError('--model-factory must be module:factory')
    factory = getattr(import_module(module), name, None)
    if not callable(factory):
        raise ValueError(f'Model factory is not callable: {spec}')
    return factory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selectors = parser.add_mutually_exclusive_group(required=True)
    selectors.add_argument('--checkpoint', type=Path, help='Model checkpoint file or directory')
    selectors.add_argument('--model-dir', type=Path, help='ACT training directory containing best.ckpt')
    parser.add_argument('--model-factory', metavar='MODULE:FACTORY', help='Local policy loader for the HTTP API')
    flash_sibling = Path(__file__).resolve().parents[2] / 'flash-aloha'
    parser.add_argument('--flash-root', type=Path, default=os.environ.get('ALOHA_FLASH_ROOT', str(flash_sibling)),
                        help='Flash ALOHA source checkout for ACT (default: sibling flash-aloha)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backend', choices=('http', 'act-tcp'), default='http')
    parser.add_argument('--port', type=int, help='Loopback port (default 8000 for HTTP, 8765 for ACT TCP)')
    args = parser.parse_args(argv)
    if args.model_factory and (args.backend != 'http' or args.checkpoint is None):
        parser.error('--model-factory requires the HTTP backend and --checkpoint')
    port = args.port if args.port is not None else {'http': 8000, 'act-tcp': 8765}[args.backend]
    if not 1 <= port <= 65535:
        parser.error('--port must be in 1..65535')
    checkpoint = args.checkpoint if args.checkpoint is not None else args.model_dir / 'best.ckpt'
    checkpoint = checkpoint.expanduser().absolute()
    address = ('127.0.0.1', port)

    try:
        capture_gc = None
        if args.model_factory:
            policy = load_factory(args.model_factory)(checkpoint=checkpoint, device=args.device)
        else:
            from .act_checkpoint import ActCheckpointPolicy

            policy = ActCheckpointPolicy(checkpoint, args.flash_root, args.device)
            from contracts import capture_gc

        info = parse_http_info(policy.info.as_dict())
        warmup = getattr(policy, 'warmup', None)
        if warmup is not None:
            warmup()
        if args.backend == 'http':
            server = make_http_server(address, info, policy.infer)
        else:
            from .act_tcp import make_tcp_server

            server = make_tcp_server(address, policy)
        with server:
            if capture_gc is not None:
                capture_gc.pause_for_stream()
            details = dict(info.as_dict(), checkpoint=str(checkpoint), device=args.device)
            print(json.dumps(details, ensure_ascii=False), flush=True)
            print(f'ALOHA VLA READY {args.backend} {address[0]}:{address[1]}', flush=True)
            try:
                server.serve_forever(poll_interval=0.1)
            finally:
                if capture_gc is not None:
                    capture_gc.collect_idle()
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError, ImportError) as exc:
        print(f'aloha_vla_server: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
