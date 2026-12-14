"""Explicit keyboard delegation to the installed, reviewed ALOHA initializer."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

from .dependencies import PROJECT, sha256


def prepare_initialization(directory, python=None):
    directory = Path(directory).expanduser().resolve()
    python = Path(python).expanduser() if python else Path.home() / 'miniconda3/envs/aloha/bin/python'
    # Keep a conda executable's own path: resolving its symlink can select a
    # different Python environment on installations using executable symlinks.
    python = python.absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(f'Original aloha Python is unavailable: {python}; use --initializer-python')
    expected = json.loads((PROJECT / 'config/initialization_sha256.json').read_text())
    for name, digest in expected.items():
        source = directory / name
        if not source.is_file() or sha256(source) != digest:
            raise RuntimeError(f'Original initialization source differs from the reviewed version: {source}')
    spec = importlib.util.spec_from_file_location('_pillow_original_setup', directory / 'hf_replay_setup.py')
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    return setup, python


class InitializationKeyboard:
    """The initiating i is consumed once; cancellation stays responsive in setup."""
    def __init__(self, keyboard):
        self.keyboard = keyboard
        self.armed = True

    def poll(self, timeout=.05):
        if self.armed:
            self.armed = False
            return 'i'
        key = self.keyboard.read(timeout)
        if key == '\x03':
            raise KeyboardInterrupt('Initialization interrupted by operator')
        return 'q' if key in ('p', ' ') else key


def run_original_initialization(setup, python, directory, keyboard, guard, log):
    def popen(command, **kwargs):
        # Use the original recording environment, not the lean inference env.
        command = list(command)
        command[0] = str(python)
        return subprocess.Popen(command, **kwargs)

    def setup_log(message):
        if message.startswith('Press i to initialize'):
            message = ('i received: initializing LEFT then RIGHT. p / Space / q / e / Esc cancels; '
                       'Ctrl+C exits. On success stay HELD until a separate s key.')
        # The upstream helper formats its log with sys.executable; show the
        # actual selected environment used by the subprocess wrapper.
        if message.startswith('INITIALIZING '):
            import sys
            message = message.replace(sys.executable, str(python), 1)
        log(message)

    return setup.initialize_both_arms(InitializationKeyboard(keyboard), guard,
        initializer=Path(directory) / 'one_side_teleop.py', log=setup_log, popen=popen)
