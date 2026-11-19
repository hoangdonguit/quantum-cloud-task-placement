"""Restore source, evidence, overlay in order; verify archive and all final-file hashes.
Usage: python restore_release.py BUNDLE_DIRECTORY EMPTY_DESTINATION
No dependency installation, inference, or modification of the original repository.
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(name):
    path = Path(name)
    assert not path.is_absolute() and '..' not in path.parts, f'Unsafe archive path: {name}'
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    bundle, destination = args.bundle.resolve(), args.destination.resolve()
    assert destination != bundle and (not destination.exists() or not any(destination.iterdir())), 'Destination must be empty'
    manifest = json.loads((bundle / 'RELEASE_MANIFEST.json').read_text())
    destination.mkdir(parents=True, exist_ok=True)
    for entry in manifest['restore_order']:
        archive_path = bundle / safe_relative(entry['archive'])
        assert sha256(archive_path) == entry['sha256'], f'Archive checksum mismatch: {archive_path}'
        with tarfile.open(archive_path, 'r:gz') as archive:
            for member in archive.getmembers():
                safe_relative(member.name)
                assert member.isfile() or member.isdir(), f'Links/devices are not allowed: {member.name}'
            archive.extractall(destination, filter='data')
    for name in manifest.get('removed_files', []):
        path = destination / safe_relative(name)
        if path.exists():
            assert path.is_file(), f'Refuse directory deletion: {path}'
            path.unlink()
    for name, expected in manifest['final_files'].items():
        assert sha256(destination / safe_relative(name)) == expected, f'File checksum mismatch: {name}'
    actual = {str(path.relative_to(destination)) for path in destination.rglob('*') if path.is_file()}
    assert actual == set(manifest['final_files']), 'Unexpected or missing files'
    print(json.dumps({'restored': str(destination), 'files_verified': len(actual),
                      'archive_order': [entry['archive'] for entry in manifest['restore_order']],
                      'level': 'archive and complete file hashes; not load/inference'}, indent=2))


if __name__ == '__main__':
    main()
