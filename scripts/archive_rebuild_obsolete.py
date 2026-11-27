"""Archive a fixed, reviewed list of obsolete engineering outputs, then remove.

Default is inventory only. --apply requires byte verification of every tar member
before removal. Never includes official results, raw main results or pilot states.
"""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rebuild.io import atomic_json, sha

REVIEWED = [f'results/rebuild_20261123_smoke_v{number}' for number in [1,2,3,4]] + [
    'results/rebuild_20261123_preflight_final',
    'results/rebuild_mqt_official_survey_20261123',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    args = parser.parse_args()
    destination = ROOT.parent/'quantum-results-backup/cleanup_20261123_rebuild'
    archive = destination/'obsolete_engineering_v1.tar.gz'
    records = []
    for name in REVIEWED:
        directory = ROOT/name
        if not directory.exists():continue
        for path in sorted(directory.rglob('*')):
            if path.is_symlink():raise RuntimeError(f'Unreviewed symlink: {path}')
            if path.is_file():records.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha(path)})
    print(json.dumps({'directories':REVIEWED,'files':len(records),'bytes':sum(r['bytes'] for r in records),'archive':str(archive),'apply':args.apply},indent=2))
    if not args.apply or not records:return
    if archive.exists():raise RuntimeError('Archive exists; verify existing operation instead of overwriting')
    import psutil
    for process in psutil.process_iter():
        try:
            for opened in process.open_files():
                if any(Path(opened.path).is_relative_to(ROOT/name) for name in REVIEWED):
                    raise RuntimeError(f'File still open by PID{process.pid}: {opened.path}')
        except (psutil.AccessDenied,psutil.NoSuchProcess):
            continue
    destination.mkdir(parents=True,exist_ok=True)
    manifest = {'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'original_root':str(ROOT),'records':records,
                'reason':'Synthetic/full-FIFO engineering smoke superseded by MQT compact real-runner smoke; failed API survey retained for technical history',
                'replacement':'results/rebuild_mqt_v3_smoke_20261123 and results/rebuild_mqt_official_survey_20261123_v2',
                'restore':'Extract into an empty directory; member names retain original results/... paths. Never overwrite live results.'}
    atomic_json(destination/'MANIFEST.json',manifest)
    with tarfile.open(archive,'x:gz') as stream:
        for record in records:
            path = ROOT/record['path']
            stream.add(path,arcname=record['path'],recursive=False)
    import hashlib
    with tarfile.open(archive,'r:gz') as stream:
        if sorted(member.name for member in stream.getmembers()) != sorted(r['path'] for r in records):
            raise RuntimeError('Archive inventory mismatch')
        for record in records:
            archived = stream.extractfile(record['path'])
            digest = hashlib.sha256()
            for block in iter(lambda:archived.read(1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=record['sha256'] or sha(ROOT/record['path'])!=record['sha256']:
                raise RuntimeError('Archive/source bytes changed; nothing removed')
    (destination/'SHA256SUMS').write_text(f'{sha(archive)}  {archive.name}\n{sha(destination/"MANIFEST.json")}  MANIFEST.json\n')
    archive_digest = sha(archive)
    catalog_path = ROOT/'results_summary/cleanup_20261119/CLEANUP_CATALOG.json'
    catalog = json.loads(catalog_path.read_text())
    for record in records:
        catalog['entries'].append({**record,'action':'archive','archive':str(archive),'archive_sha256':archive_digest,
                                   'reason':manifest['reason'],'replacement':manifest['replacement']})
    catalog['rebuild_20261123_archive'] = {'path':str(archive),'sha256':archive_digest,'verified_every_member':True,
                                         'manifest':str(destination/'MANIFEST.json'),'files':len(records)}
    atomic_json(catalog_path,catalog)
    for name in REVIEWED:
        directory = ROOT/name
        if directory.exists():shutil.rmtree(directory)
    print('Archived, verified, catalogued and removed reviewed obsolete engineering directories.',flush=True)


if __name__=='__main__':
    main()
