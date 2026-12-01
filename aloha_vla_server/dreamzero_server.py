"""Separate DreamZero HTTP service; does not load ACT code or its Python environment."""
import argparse
from contextlib import ExitStack
import json
import logging
from pathlib import Path

from .contracts import CAMERAS
from .dreamzero_checkpoint import DreamZeroCheckpointPolicy
from .dreamzero_http import make_server


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dreamzero-root', type=Path, required=True, help='DreamZero 代码仓库根目录')
    parser.add_argument('--checkpoint', type=Path, required=True, help='DreamZero checkpoint-N 目录，非 ACT .ckpt')
    parser.add_argument('--train-data', type=Path, required=True, help='该节点对应训练集目录，只读 meta/')
    parser.add_argument('--gpu', type=int, choices=range(1, 7), default=1, help='已分配的物理 GPU 1–6，默认单卡 1')
    parser.add_argument('--host', default='127.0.0.1', help='直连用服务器内网 IP 或 0.0.0.0；默认回环')
    parser.add_argument('--port', type=int, default=8001, help='DreamZero 默认 8001，与 ACT 默认 8000 分开')
    parser.add_argument('--weight-mode', choices=('bf16', 'int8-weight-only'), default='bf16')
    parser.add_argument('--seed', type=int, default=1140, help='每个独立窗口的固定种子')
    parser.add_argument('--base', type=Path, help='AgiBot 基座，默认沿用训练配置')
    parser.add_argument('--wan', type=Path, help='Wan2.1-I2V-14B-480P 目录，迁移时可指定')
    parser.add_argument('--tokenizer', type=Path, help='umt5-xxl tokenizer 目录，迁移时可指定')
    parser.add_argument('--check-only', action='store_true', help='仅校验文件头与训练统计，不加载模型/GPU/网络')
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error('--port must be 0..65535 (0 = an automatically assigned port)')
    try:
        policy = DreamZeroCheckpointPolicy(args.checkpoint, args.train_data, args.dreamzero_root,
                                           gpu=args.gpu, base=args.base, wan=args.wan,
                                           tokenizer=args.tokenizer, weight_mode=args.weight_mode, seed=args.seed)
        if args.check_only:
            print(f'DreamZero 预检通过：{policy.checkpoint}；原生动作 [24,14] / 50Hz。'
                  '未加载模型、未使用 GPU、未监听端口。', flush=True)
            return 0
        info = policy.info_dict()
        # Bind before GPU loading, but do not accept requests until the model is ready.
        def run(q, frames):
            return policy.infer(q, dict(zip(CAMERAS, frames)), '')
        with ExitStack() as resources:
            server = make_server((args.host, args.port), info, run)
            resources.callback(server.server_close)  # Also close the socket if model loading fails.
            with policy, server:
                print('ALOHA VLA READY dreamzero ' + json.dumps(dict(info, host=args.host,
                      port=server.server_port, gpu=args.gpu), ensure_ascii=False), flush=True)
                if args.host not in ('127.0.0.1', 'localhost', '::1'):
                    logging.warning('HTTP 直连只用于可信内网：无认证/TLS，不要开放公网。')
                logging.warning('独立窗口只读预测；本服务不下发动作，也不提供实机控制器。')
                server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError, ImportError) as exc:
        logging.exception('DreamZero 服务失败：%s', exc)
        return 1
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    raise SystemExit(main())
