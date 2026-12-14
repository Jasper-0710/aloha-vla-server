"""Verify a manually copied BF16 export against its size/SHA256 manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    root = args.checkpoint.resolve()
    manifest = json.loads((root / 'export_manifest.json').read_text())
    assert manifest['precision'] == 'bf16', 'Expected a BF16 export'
    index = json.loads((root / 'model.safetensors.index.json').read_text())
    assert len(index['weight_map']) == manifest['keys']
    assert set(index['weight_map'].values()) <= set(manifest['files'])
    for name, expected in manifest['files'].items():
        path = root / name
        if path.parent != root or not path.is_file():
            raise RuntimeError(f'Missing file: {name}')
        if path.stat().st_size != expected['size']:
            raise RuntimeError(f'Incomplete file: {name}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected['sha256']:
            raise RuntimeError(f'SHA256 mismatch: {name}')
        print('PASS', name, flush=True)
    print('SUCCESS: all BF16 checkpoint files verified.')


if __name__ == '__main__':
    main()
