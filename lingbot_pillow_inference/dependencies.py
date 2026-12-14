"""Import original implementations, never patched versions of capture or execution."""
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]


def flash_root(value=None):
    bundled = PROJECT / 'runtime/flash-aloha'
    root = Path(value or os.environ.get('PILLOW_FLASH_ROOT') or (
        bundled if bundled.exists() else PROJECT.parent / 'flash-aloha')).expanduser().resolve()
    if not (root / 'src/contracts/standard_capture.py').is_file():
        raise RuntimeError(f'Missing original Flash ALOHA runtime: {root}')
    manifest = PROJECT / 'runtime/SHA256SUMS.json'
    if root == bundled.resolve() and manifest.exists():
        for name, expected in json.loads(manifest.read_text()).items():
            source = PROJECT / 'runtime' / name
            if sha256(source) != expected:
                raise RuntimeError(f'Bundled dependency differs from original: {source}')
    source_dir = str(root / 'src')
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    return root


def executor_module(directory):
    directory = Path(directory).expanduser().resolve()
    source = directory / 'replay_episodes_hf.py'
    if not source.is_file():
        raise RuntimeError(f'Missing existing replay executor: {source}')
    manifest = json.loads((PROJECT / 'config/executor_sha256.json').read_text())
    for name, expected in manifest.items():
        if sha256(directory / name) != expected:
            raise RuntimeError(f'Existing executor differs from the reviewed version: {directory / name}')
    sys.path.insert(0, str(directory))
    import replay_episodes_hf
    if Path(replay_episodes_hf.__file__).resolve() != source:
        raise RuntimeError('Another replay_episodes_hf module was already imported')
    return replay_episodes_hf


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def log_path(name):
    # Call flash_root before this function. Respect the training repository's overrides.
    from config.paths import INFERENCE_LOG_DIR
    return INFERENCE_LOG_DIR / 'pillow' / name
