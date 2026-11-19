"""Create a NEW versioned source/evidence/overlay snapshot without touching old bundles.
Run from any directory. --base contains the immutable original source/evidence archives.
--output must not exist. Input files come from COMMIT_FILES.txt; no Git staging occurs.
"""
import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def selected_files():
    paths = set()
    manifest = ROOT / 'docs/COMMIT_FILES.txt'
    for name in manifest.read_text().splitlines():
        path = ROOT / name
        if not path.exists():
            # Explicit tracked deletions are allowed in the commit list.
            continue
        candidates = path.rglob('*') if path.is_dir() else [path]
        paths.update(file for file in candidates if file.is_file() and '__pycache__' not in file.parts)
    demo_evidence = ROOT / 'results/release_fresh_env_20261118'
    paths.update(path for path in demo_evidence.rglob('*') if path.is_file())
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    final_files = {}
    order = []
    for name in ['nt409_source.tar.gz', 'nt409_evidence.tar.gz']:
        source, destination = args.base / name, args.output / name
        shutil.copy2(source, destination)
        assert sha256(source) == sha256(destination)
        with tarfile.open(destination) as archive:
            for member in archive.getmembers():
                if member.isfile():
                    final_files[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
        order.append({'archive': name, 'sha256': sha256(destination), 'bytes': destination.stat().st_size})
    changed = []
    overlay = args.output / 'release_overlay.tar.gz'
    with tarfile.open(overlay, 'w:gz') as archive:
        for path in sorted(selected_files()):
            name, digest = str(path.relative_to(ROOT)), sha256(path)
            if final_files.get(name) != digest:
                archive.add(path, arcname=name, recursive=False)
                changed.append(name)
            final_files[name] = digest
    order.append({'archive': overlay.name, 'sha256': sha256(overlay), 'bytes': overlay.stat().st_size})
    # Tombstones come from the cleanup catalog, not altered historical manifests.
    catalog = json.loads((ROOT/'results_summary/cleanup_20261119/CLEANUP_CATALOG.json').read_text())
    removed = sorted({entry['path'] for entry in catalog['entries']
                      if entry['action'].startswith(('archive', 'delete')) and not (ROOT/entry['path']).exists()})
    for name in removed:
        final_files.pop(name, None)
    manifest = {
        'restore_order': order, 'overlay_files': changed, 'removed_files': removed,
        'final_files': dict(sorted(final_files.items())),
        'external_dependencies': [
            'CPython3.12/venv/pip and platform libraries; internet/package indexes or external wheel cache',
            'requirements.txt + requirements-report.txt; historical tested freeze: results_summary/release_20261118/fresh_environment_freeze.txt',
            'Word desktop/fonts for final PDF; no accepted PDF in this snapshot',
            'Historical one-off tools/render outputs: see CLEANUP_CATALOG.json; not needed for tests/demo/table rebuild',
        ],
        'PDF_accepted': False, 'backup_scope': 'same machine; not an off-machine backup',
    }
    (args.output / 'RELEASE_MANIFEST.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    shutil.copy2(ROOT / 'scripts/restore_release.py', args.output / 'restore_release.py')
    shutil.copy2(ROOT / 'docs/HANDOFF.md', args.output / 'README_RESTORE.md')
    files = [*args.output.glob('*.tar.gz'), args.output / 'RELEASE_MANIFEST.json', args.output / 'restore_release.py', args.output / 'README_RESTORE.md']
    (args.output / 'SHA256SUMS').write_text(''.join(f'{sha256(path)}  {path.name}\n' for path in sorted(files)))
    print(json.dumps({'directory': str(args.output.resolve()), 'files': len(final_files), 'overlay_files': len(changed)}, indent=2))


if __name__ == '__main__':
    main()
