"""Observe unmodified ACT chunks locally; no ROS imports or command publishers.

The GPU process only copies into a bounded queue. A child process saves the raw
arrays and owns the optional window. Closing the window never stops a robot.
"""
import argparse
from copy import deepcopy
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
from queue import Empty, Full
import tempfile
import time

import numpy as np

WINDOW = 'Pillow inference - RAW action trajectories (display only)'
JOINTS = ('waist', 'shoulder', 'elbow', 'forearm_roll', 'wrist_angle', 'wrist_rotate', 'gripper')
NAMES = tuple(f'{side}/{joint}' for side in ('left', 'right') for joint in JOINTS)
GRIPPERS = (6, 13)
FPS = 50


def prediction_packet(state, actions, metadata=None):
    """Take owned, unreshaped values; only schema/finite checks, no range gates."""
    state, actions = np.array(state, copy=True), np.array(actions, copy=True)
    if state.shape != (14,) or actions.shape != (50, 14):
        raise ValueError('Expected state[14] and raw actions[50,14]')
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError('Preview requires finite numeric values')
    return dict(state=state, actions=actions, metadata=deepcopy(metadata or {}),
                received_wall=time.time(), received_monotonic=time.monotonic())


def save_prediction(directory, packet):
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    metadata = dict(packet['metadata'], schema='pillow_raw_action_preview.v1', fps=FPS,
                    received_wall=packet['received_wall'], reshaped=False,
                    physical_execution_confirmed=False,
                    arm_units='rad', gripper_action_units='raw normalized action',
                    gripper_state_units='normalized finger position; different from action basis')
    # Unique filenames contain no request-controlled path components. No pickle.
    with tempfile.NamedTemporaryFile(prefix='prediction_', suffix='.npz', dir=directory,
                                     delete=False) as handle:
        np.savez(handle, state=packet['state'], raw_actions=packet['actions'],
                 metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)))
        return Path(handle.name)


def load_prediction(path):
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(str(saved['metadata_json'].item()))
        if metadata.get('schema') != 'pillow_raw_action_preview.v1' or metadata.get('fps') != FPS:
            raise ValueError('Unsupported raw prediction file')
        return prediction_packet(saved['state'], saved['raw_actions'], metadata)


def render_actions(packet=None, frame=0):
    """Plot raw output with an animated cursor; this is not a physics simulation."""
    import cv2
    image = np.full((850, 1280, 3), (23, 23, 23), np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(value, x, y, color=(210, 210, 210), size=.43):
        cv2.putText(image, value, (x, y), font, size, color, 1, cv2.LINE_AA)

    text('RAW MODEL OUTPUT | 50 targets / 50 Hz | no clipping, slew or entry rejection in this display',
         12, 24, (80, 220, 240), .54)
    text('Space: pause cursor | A/D: step | Q/Esc: close display only (NOT a robot stop)', 12, 47)
    if packet is None:
        text('Waiting for a prediction request. Robot --shadow-seconds reads observations without sending targets.',
             12, 80)
        return image
    actions, state = packet['actions'], packet['state']
    frame = int(np.clip(frame, 0, 49))
    clock = datetime.fromtimestamp(packet['received_wall']).strftime('%H:%M:%S')
    request = str(packet['metadata'].get('request_id', 'saved prediction'))[:70]
    text(f'Received {clock} | request {request} | cursor action[{frame}] t={frame/FPS:.2f}s', 12, 72)
    for joint, name in enumerate(NAMES):
        row, col = joint % 7, joint // 7
        x, y = 14 + 640 * col, 100 + 105 * row
        values = actions[:, joint].astype(np.float64)
        gripper = joint in GRIPPERS
        units = 'raw norm' if gripper else 'rad'
        peak = float(np.max(np.abs(np.diff(values))) * FPS)
        text(f'{name} [{units}]   target={values[frame]:+.4f}   peak step/s={peak:.3f}', x, y)
        if gripper:
            # Recording state uses normalized finger translation while action
            # uses normalized gripper motor angle. Do not subtract/overlay them.
            detail = f'action motor equivalent={values[frame]*1.491:+.4f}rad; state finger norm={state[joint]:+.4f} (different basis)'
        else:
            detail = f'state={state[joint]:+.4f}rad   first-state={values[0]-state[joint]:+.4f}rad   range={values.min():+.3f}..{values.max():+.3f}'
        text(detail, x, y + 17, size=.36)
        low, high = float(values.min()), float(values.max())
        if not gripper:
            low, high = min(low, float(state[joint])), max(high, float(state[joint]))
        padding = max((high-low)*.1, .01)
        low, high = low-padding, high+padding
        plot_x, plot_y, width, height = x + 54, y + 26, 550, 50
        cv2.rectangle(image, (plot_x, plot_y), (plot_x+width, plot_y+height), (65, 65, 65), 1)
        text(f'{high:+.2f}', x, plot_y+10, size=.34)
        text(f'{low:+.2f}', x, plot_y+height, size=.34)

        def ordinate(value):
            return int(round(plot_y+height-(value-low)/(high-low)*height))

        points = np.column_stack((plot_x+np.arange(50)*width/49,
                                  [ordinate(v) for v in values])).astype(np.int32)
        if not gripper:
            yy = ordinate(float(state[joint]))
            cv2.line(image, (plot_x, yy), (plot_x+width, yy), (120, 120, 120), 1)
        cv2.polylines(image, [points], False, (70, 210, 100), 1, cv2.LINE_AA)
        xx = int(points[frame, 0])
        cv2.line(image, (xx, plot_y), (xx, plot_y+height), (240, 180, 70), 1)
        cv2.circle(image, tuple(points[frame]), 3, (240, 180, 70), -1)
    text('Green: raw targets | gray: measured arm state | each graph scales independently | 0.00..0.98s per chunk',
         12, 828, size=.46)
    return image


def _worker(queue, stop, ready, show_window, directory):
    opened = False
    started = False
    packet, cursor, paused = None, 0, False
    last_step = time.monotonic()
    try:
        if directory:
            Path(directory).expanduser().mkdir(parents=True, exist_ok=True)
        if show_window:
            import cv2
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW, render_actions())
            cv2.waitKey(1)
            opened = True
        ready.send(None)
        started = True
        while not stop.is_set():
            try:
                latest = queue.get(timeout=.02)
            except Empty:
                latest = None
            if latest is not None:
                packet, cursor = latest, 0
                last_step = time.monotonic()
                if directory:
                    save_prediction(directory, packet)
            if opened:
                now = time.monotonic()
                if not paused and now-last_step >= 1/FPS:
                    cursor = (cursor + max(1, int((now-last_step)*FPS))) % 50
                    last_step = now
                cv2.imshow(WINDOW, render_actions(packet, cursor))
                key = cv2.waitKey(1) & 0xff
                if key == 32:
                    paused = not paused
                elif key in (ord('a'), ord('d')):
                    paused = True
                    cursor = (cursor + (1 if key == ord('d') else -1)) % 50
                if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    cv2.destroyWindow(WINDOW)
                    opened = False
                    print('RAW ACTION DISPLAY CLOSED. Robot execution is unaffected; use its terminal to stop.', flush=True)
        # Flush accepted log items on normal server shutdown.
        if directory:
            while True:
                try:
                    save_prediction(directory, queue.get(timeout=.05))
                except Empty:
                    break
    except Exception as exc:
        if not started:
            ready.send(f'{type(exc).__name__}: {exc}')
        else:
            print(f'RAW ACTION MONITOR STOPPED: {type(exc).__name__}: {exc}', flush=True)
    finally:
        ready.close()
        if opened:
            cv2.destroyWindow(WINDOW)


class RawActionMonitor:
    def __init__(self, *, show_window=False, log_dir=None):
        context = mp.get_context('spawn')
        self.queue = context.Queue(maxsize=16)
        self.stop = context.Event()
        self.dropped = 0
        parent, child = context.Pipe(duplex=False)
        directory = str(Path(log_dir).expanduser().resolve()) if log_dir else None
        self.process = context.Process(target=_worker,
            args=(self.queue, self.stop, child, show_window, directory), daemon=True,
            name='pillow-raw-actions')
        self.process.start()
        child.close()
        try:
            if not parent.poll(8.):
                raise RuntimeError('Raw action monitor did not start')
            error = parent.recv()
            if error is not None:
                raise RuntimeError(error)
        except BaseException:
            self.close()
            raise
        finally:
            parent.close()

    def submit(self, state, actions, metadata):
        packet = prediction_packet(state, actions, metadata)
        if not self.process.is_alive():
            return False
        try:
            self.queue.put_nowait(packet)
            return True
        except Full:
            self.dropped += 1
            print(f'RAW ACTION MONITOR: queue full, dropped preview/log #{self.dropped}; prediction unchanged.', flush=True)
            return False

    def close(self):
        self.stop.set()
        self.process.join(timeout=2.)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.)
        self.queue.cancel_join_thread()
        self.queue.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Replay a saved raw action chunk locally; no robot communication')
    parser.add_argument('prediction', help='prediction_*.npz saved by --action-log-dir')
    args = parser.parse_args(argv)
    packet = load_prediction(args.prediction)
    import cv2
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cursor, paused, previous = 0, False, time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if not paused and now-previous >= 1/FPS:
                cursor = (cursor + max(1, int((now-previous)*FPS))) % 50
                previous = now
            cv2.imshow(WINDOW, render_actions(packet, cursor))
            key = cv2.waitKey(10) & 0xff
            if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32:
                paused = not paused
                previous = time.monotonic()
            elif key in (ord('a'), ord('d')):
                paused = True
                cursor = (cursor + (1 if key == ord('d') else -1)) % 50
    finally:
        cv2.destroyWindow(WINDOW)


if __name__ == '__main__':
    main()
