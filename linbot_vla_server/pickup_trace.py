"""Small JSONL recorder shared by the pickup and place endpoints."""
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from uuid import uuid4


DEFAULT_DIR = Path(__file__).resolve().parents[1] / 'logs' / 'pickup'
MAX_BYTES = 128 * 1024 * 1024


class PickupTrace:
    """Enqueue immutable records only. Never serialize or touch disk in a control tick."""

    def __init__(self, directory, role, **settings):
        mode = 'place' if settings.get('mode') == 'place' else 'pickup'
        directory = Path(directory or DEFAULT_DIR.with_name(mode)).expanduser().resolve()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        stamp = time.strftime('%Y%m%d-%H%M%S')
        self.path = directory / f'{role}-{stamp}-{uuid4().hex[:8]}.jsonl'
        self._events = queue.Queue(maxsize=512)
        self._closing = threading.Event()
        self.dropped = 0
        self._writer = threading.Thread(target=self._write, name='pickup-trace', daemon=True)
        self._file = os.fdopen(os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb')
        try:
            self.emit('session', schema='aloha.pickup.trace.v1', role=role, **settings)
            self._writer.start()
        except BaseException:
            self._file.close()
            raise
        print(f'{mode.upper()} TRACE | {self.path}', file=sys.stderr, flush=True)

    def emit(self, event, **fields):
        if self._closing.is_set():
            return
        try:
            self._events.put_nowait(dict(event=event, t=time.monotonic(), wall_ns=time.time_ns(), **fields))
        except queue.Full:
            self.dropped += 1

    def _line(self, row):
        data = (json.dumps(row, default=lambda x: x.tolist(), allow_nan=False,
                           separators=(',', ':')) + '\n').encode()
        if self._file.tell() + len(data) > MAX_BYTES:
            raise OSError('session reached the 128 MiB trace limit')
        self._file.write(data)
        self._file.flush()

    def _write(self):
        try:
            with self._file:
                while not self._closing.is_set() or not self._events.empty():
                    try:
                        row = self._events.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    try:
                        self._line(row)
                    except (ValueError, TypeError, OverflowError, AttributeError):
                        self.dropped += 1
                self._line(dict(event='end', t=time.monotonic(), wall_ns=time.time_ns(), dropped=self.dropped))
        except Exception as exc:
            self._closing.set()
            print(f'PICKUP TRACE stopped | {exc}', file=sys.stderr, flush=True)

    def close(self):
        self._closing.set()
        self._writer.join(timeout=2)
        if self.dropped or self._writer.is_alive():
            print(f'PICKUP TRACE incomplete | dropped={self.dropped}, pending={self._events.qsize()}',
                  file=sys.stderr, flush=True)


def open_trace(stack, directory, role, **settings):
    try:
        trace = PickupTrace(directory, role, **settings)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'PICKUP TRACE disabled | {exc}', file=sys.stderr, flush=True)
        return None
    stack.callback(trace.close)
    return trace
