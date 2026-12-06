"""Verify extracted evidence bundle bytes without repo/raw/model dependencies."""
import hashlib
import json
from pathlib import Path
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve()
manifest=json.loads((root/'MANIFEST.json').read_text())
for name,expected in manifest['files'].items():
    path=root/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit('FAIL: '+name)
print('PASS:',len(manifest['files']),'bundle files match SHA256; raw/model reproduction requires external repo artifacts')
