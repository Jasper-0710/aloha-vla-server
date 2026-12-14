"""Start/status/stop this inference service only; never manage training or robots."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
STATE=ROOT/'logs/service.json'


def start_ticks(pid):
    return Path(f'/proc/{pid}/stat').read_text().rpartition(')')[2].split()[19]


def matches(record):
    try:
        pid=int(record['pid'])
        command=Path(f'/proc/{pid}/cmdline').read_bytes()
        return (start_ticks(pid)==record['start_ticks'] and
                (b'lingbot_pillow_inference.server' in command or
                 b'lingbot_pillow_inference.http_launch' in command or
                 str(ROOT/'scripts/gpu_server.sh').encode() in command))
    except (OSError,KeyError,ValueError,IndexError):
        return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--stop',action='store_true')
    modes.add_argument('--status',action='store_true')
    modes.add_argument('--adopt-pid',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--checkpoint')
    parser.add_argument('--gpu',default='0')
    parser.add_argument('--bind',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--memory-fraction',type=float,default=.9)
    parser.add_argument('--num-steps',type=int,default=10)
    parser.add_argument('--precision',choices=('bf16','fp32'),default='bf16')
    parser.add_argument('--no-compile',action='store_true')
    args=parser.parse_args()
    (ROOT/'logs').mkdir(exist_ok=True)
    record=json.loads(STATE.read_text()) if STATE.exists() else None
    running=record is not None and matches(record)
    if args.stop:
        if running:
            os.kill(record['pid'],signal.SIGINT)
            for _ in range(100):
                if not matches(record):break
                time.sleep(.1)
            else:raise RuntimeError('Inference service has not exited; inspect logs/server.log')
        STATE.unlink(missing_ok=True)
        print('Inference service stopped. No training or robot process was signalled.')
        return
    if args.status:
        if not running:
            print(json.dumps({'running':False}));return
        if record.get('backend') == 'http':
            from lingbot_pillow_inference.http_client import Client
            client=Client(f"http://{record['host']}:{record['port']}",timeout=3)
        else:
            from lingbot_pillow_inference.wire import Client
            client=Client(record['host'],record['port'],timeout=3)
        report=dict(record,running=True)
        try:report.update(ready=True,identity=client.hello())
        except Exception as error:report.update(ready=False,detail=str(error))
        finally:client.close()
        print(json.dumps(report,indent=2));return
    if running:
        print(f"Already running: PID {record['pid']}, {record['host']}:{record['port']}");return
    if not args.gpu.isdigit() or not 1<=args.port<=65535 or not 0<args.memory_fraction<=1:
        parser.error('Invalid gpu, port or memory fraction')
    if args.bind != '127.0.0.1':
        parser.error('The standard HTTP launcher binds 127.0.0.1; use the standard SSH tunnel')
    if args.adopt_pid:
        pid=args.adopt_pid
        command=Path(f'/proc/{pid}/cmdline').read_bytes()
        if b'lingbot_pillow_inference.http_launch' not in command:
            raise RuntimeError('Refusing to adopt a non-inference process')
    else:
        if not args.checkpoint:parser.error('--checkpoint is required when starting')
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind((args.bind,args.port))
        command=['bash',str(ROOT/'scripts/gpu_server.sh'),'--checkpoint',str(Path(args.checkpoint).resolve()),
                 '--bind',args.bind,'--port',str(args.port),'--num-steps',str(args.num_steps),
                 '--precision',args.precision,'--memory-fraction',str(args.memory_fraction)]
        if args.no_compile:command.append('--no-compile')
        environment=os.environ.copy();environment['LINGBOT_GPU']=args.gpu
        with (ROOT/'logs/server.log').open('ab') as stream:
            child=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,
                                   stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        pid=child.pid
        time.sleep(.2)
        if child.poll() is not None:raise RuntimeError('Inference startup failed; inspect logs/server.log')
    host='127.0.0.1' if args.bind=='0.0.0.0' else args.bind
    record={'pid':pid,'start_ticks':start_ticks(pid),'host':host,'port':args.port,'backend':'http',
            'gpu':args.gpu,'checkpoint':args.checkpoint,'log':str(ROOT/'logs/server.log')}
    STATE.write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))
    print('Wait for ALOHA VLA READY http in logs/server.log before making predictions.')


if __name__=='__main__':main()
