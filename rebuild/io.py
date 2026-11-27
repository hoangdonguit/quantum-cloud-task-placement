"""Atomic records, run fingerprints and deterministic serialization helpers."""
import hashlib
import json
import os
from pathlib import Path
import platform
from importlib import metadata

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def code_fingerprint():
    paths = [p for folder in ['src', 'algorithms', 'experiments']
             for p in (ROOT / folder).rglob('*.py')]
    paths += [ROOT/'rebuild'/name for name in ['__init__.py','io.py','environment.py','training.py','benchmark.py','final.py']]
    paths += [ROOT/'rebuild'/name for name in ['factory.py','research_environment.py','legacy_corpus.py','variants.py']]
    paths += [ROOT/'scripts/rebuild.py', ROOT/'requirements.txt', ROOT/'requirements-report.txt', ROOT/'requirements-rebuild.txt']
    files = {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
    versions = {p: metadata.version(p) for p in ['numpy', 'pandas', 'torch', 'gymnasium', 'stable-baselines3', 'sb3-contrib', 'qiskit', 'qiskit-aer', 'simpy', 'psutil']}
    payload = {'files': files, 'versions': versions, 'python': platform.python_version()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload
