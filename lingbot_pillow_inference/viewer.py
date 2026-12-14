"""Optional desktop display of images actually decoded by the GPU server.

A separate process owns the GUI. One shared slot holds preview-only copies;
neither side waits for its lock, and no image is returned to policy execution.
"""
import multiprocessing as mp
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from .dependencies import flash_root
from .model import CAMERAS

WINDOW = 'Pillow inference - received cameras'
CAPACITY = 3 * 480 * 640 * 3


class LatestFrames:
    """Bounded, nonblocking preview channel with owned pixels and metadata."""

    def __init__(self, context):
        self.pixels = context.RawArray('B', CAPACITY)
        # count, height, width, RGB flag, monotonic receipt, wall receipt
        self.metadata = context.RawArray('d', 6)
        self.lock = context.Lock()

    def publish(self, frames, source_color):
        arrays = [np.asarray(frames[name]) for name in CAMERAS]
        shape = arrays[0].shape
        if (source_color not in ('RGB', 'BGR') or shape not in ((480, 640, 3), (224, 224, 3))
                or any(a.shape != shape or a.dtype != np.uint8 for a in arrays)):
            raise ValueError('Preview requires three decoded uint8 camera images')
        if not self.lock.acquire(False):
            return False
        try:
            target = np.frombuffer(self.pixels, np.uint8, count=3 * arrays[0].size).reshape(3, *shape)
            for index, array in enumerate(arrays):
                np.copyto(target[index], array)
            self.metadata[:] = (self.metadata[0] + 1, shape[0], shape[1],
                                source_color == 'RGB', time.monotonic(), time.time())
            return True
        finally:
            self.lock.release()

    def snapshot(self, last_count=0):
        if not self.lock.acquire(False):
            return None
        try:
            count, height, width, rgb, received, wall = self.metadata[:]
            if count <= last_count:
                return None
            shape = (3, int(height), int(width), 3)
            pixels = np.frombuffer(self.pixels, np.uint8, count=int(np.prod(shape))).reshape(shape).copy()
            return dict(count=int(count), images=pixels, source_color='RGB' if rgb else 'BGR',
                        received_monotonic=received, received_wall=wall)
        finally:
            self.lock.release()


def render_preview(snapshot, now=None):
    """Convert copies for display only; never used by policy preprocessing."""
    import cv2
    canvas = np.full((328, 984, 3), (27, 27, 27), np.uint8)
    now = time.monotonic() if now is None else now
    if snapshot is None:
        title, color = 'Waiting for a prediction request from the robot...', (70, 200, 250)
    else:
        age = max(0., now - snapshot['received_monotonic'])
        clock = datetime.fromtimestamp(snapshot['received_wall'], ZoneInfo('Asia/Shanghai')).strftime('%H:%M:%S')
        status = 'NO NEW REQUEST' if age > 2. else 'RECEIVING'
        title = f"{status} | received #{snapshot['count']} at {clock} | age {age:.1f}s"
        color = (70, 170, 250) if age > 2. else (100, 220, 100)
    cv2.putText(canvas, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .57, color, 1, cv2.LINE_AA)
    for index, name in enumerate(CAMERAS):
        x = 8 + index * 328
        cv2.putText(canvas, name, (x, 49), cv2.FONT_HERSHEY_SIMPLEX, .55, (235, 235, 235), 1, cv2.LINE_AA)
        if snapshot is not None:
            image = snapshot['images'][index]
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if snapshot['source_color'] == 'RGB' else image
            canvas[58:298, x:x + 320] = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, 'GPU input previews | update on prediction requests | Q / Esc closes only this window',
                (10, 320), cv2.FONT_HERSHEY_SIMPLEX, .43, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def _window(buffer, stop, ready, source):
    flash_root(source)
    from contracts import capture_gc
    capture_gc.pause_for_stream()
    import cv2
    started = False
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 984, 328)
        cv2.imshow(WINDOW, render_preview(None))
        cv2.waitKey(1)
        ready.send(None)
        started = True
        snapshot, count = None, 0
        while not stop.is_set():
            latest = buffer.snapshot(count)
            if latest is not None:
                snapshot, count = latest, latest['count']
            cv2.imshow(WINDOW, render_preview(snapshot))
            key = cv2.waitKey(33) & 0xff
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    except Exception as exc:
        if not started:
            ready.send(f'{type(exc).__name__}: {exc}')
        else:
            print(f'CAMERA VIEWER STOPPED: {exc}', flush=True)
    finally:
        ready.close()
        cv2.destroyAllWindows()
        capture_gc.collect_idle()


class CameraViewer:
    def __init__(self, source=None):
        if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
            raise RuntimeError('--viewer requires a local desktop DISPLAY')
        context = mp.get_context('spawn')  # Never fork a process that has initialized CUDA.
        self.buffer = LatestFrames(context)
        self.stop = context.Event()
        parent, child = context.Pipe(duplex=False)
        self.process = context.Process(target=_window, args=(self.buffer, self.stop, child,
                                       str(flash_root(source))), daemon=True, name='pillow-camera-viewer')
        self.process.start()
        child.close()
        try:
            if not parent.poll(8.):
                raise RuntimeError('Camera window did not open; check the desktop/OpenCV GUI build')
            error = parent.recv()
            if error is not None:
                raise RuntimeError(error)
        except BaseException:
            self.close()
            raise
        finally:
            parent.close()

    def submit(self, frames, source_color):
        if self.process.is_alive():
            return self.buffer.publish(frames, source_color)
        return False

    def close(self):
        self.stop.set()
        self.process.join(timeout=2.)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.)
