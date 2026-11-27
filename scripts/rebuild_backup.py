"""Copy the on-disk project into backup/<UTC timestamp>, verify every file hash.
Existing results are never moved. Unsaved editor buffers cannot be captured.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    destination = ROOT / 'backup' / stamp
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    excluded = {'.git', 'backup', '.venv', 'venv', '__pycache__'}
    for directory, names, files in os.walk(ROOT):
        names[:] = sorted(name for name in names if name not in excluded)
        for name in sorted(files):
            source = Path(directory) / name
            relative = source.relative_to(ROOT)
            target = destination / 'tree' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_symlink():
                target.symlink_to(os.readlink(source))
                records.append({'path': str(relative), 'symlink': os.readlink(source)})
                continue
            before = source.stat()
            digest = sha(source)
            shutil.copy2(source, target)
            assert sha(target) == digest and sha(source) == digest, f'File changed during copy: {source}'
            assert source.stat().st_mtime_ns == before.st_mtime_ns, f'Concurrent write: {source}'
            records.append({'path': str(relative), 'bytes': before.st_size, 'sha256': digest})
    for args, name in [(['git', 'status', '--porcelain=v1'], 'git_status.txt'),
                       (['git', 'diff', '--binary'], 'working.diff'),
                       (['git', 'diff', '--cached', '--binary'], 'staged.diff'),
                       ([sys.executable, '-m', 'pip', 'freeze'], 'dependencies.txt'),
                       (['ps', '-eo', 'pid,etime,args'], 'processes.txt')]:
        result = subprocess.run(args, cwd=ROOT, capture_output=True, check=True)
        (destination / name).write_bytes(result.stdout)
    subprocess.run(['git', 'bundle', 'create', str(destination / 'history.bundle'), '--all'], cwd=ROOT, check=True, capture_output=True)
    manifest = {'original_root': str(ROOT), 'created_utc': stamp,
                'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'interpreter': sys.executable, 'records': records,
                'verification': 'Every copied regular file matched source SHA256 before/after copy; no result moved',
                'excluded': sorted(excluded), 'editor_limit': 'On-disk bytes only; an open editor may have unsaved changes'}
    (destination / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2))
    (destination / 'RESTORE.txt').write_text('Restore tree/ into a NEW empty directory; never overlay the live repository.\nMANIFEST.json maps every original path to SHA256. history.bundle contains committed Git history; working.diff/staged.diff and tree/ retain uncommitted state.\nRuntime dependencies are not bundled; dependencies.txt records versions. Historical outputs remain in the live repository as well.\n')
    files = [path for path in destination.iterdir() if path.is_file()]
    (destination / 'SHA256SUMS').write_text(''.join(f'{sha(path)}  {path.name}\n' for path in sorted(files)))
    print(json.dumps({'backup': str(destination), 'files_verified': len(records), 'bytes': sum(record.get('bytes', 0) for record in records)}, indent=2))


if __name__ == '__main__':
    main()
