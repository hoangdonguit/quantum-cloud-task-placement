"""Package source and evidence separately without altering official or Git.
Fresh output directory required. Retain partial archives after interruption, rerun at a new root.
"""
import argparse,hashlib,json,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();dest=a.out.resolve();assert dest!=ROOT and ROOT not in dest.parents,'Use an output root outside the repository'
    dest.mkdir(parents=True,exist_ok=False);groups={}
    roots=[ROOT/n for n in ['src','algorithms','experiments','configs','scripts','tests','tools','data','docs','results_summary']]
    files=[p for start in roots for p in start.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.pyo'] and not p.name.startswith('cache_') and not p.name.startswith('.~lock.')]
    files += [ROOT/n for n in ['README.md','requirements.txt','requirements-report.txt','.gitignore']]
    groups['source'] = sorted(set(files))
    groups['evidence']=sorted(p for folder in [ROOT/'results',ROOT/'logs'] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.pyo'])
    start=time.monotonic();manifest={'format':'two overlays extracted at repository root; no .git/credentials/.vscode/cache','archives':{},'files':{}}
    for name,paths in groups.items():
        assert paths;archive=dest/f'nt409_{name}.tar.gz';records={}
        with tarfile.open(archive,'w:gz',compresslevel=6) as t:
            for p in paths:
                rel=str(p.relative_to(ROOT));records[rel]={'bytes':p.stat().st_size,'sha256':sha(p)};t.add(p,arcname=rel,recursive=False)
        # Verify compressed contents against the file manifest; do not restore over the live repository.
        with tarfile.open(archive,'r:gz') as t:
            members=[m for m in t.getmembers() if m.isfile()];assert len(members)==len(records)
            for m in members:
                assert hashlib.sha256(t.extractfile(m).read()).hexdigest()==records[m.name]['sha256']
        manifest['files'][name]=records;manifest['archives'][archive.name]={'bytes':archive.stat().st_size,'sha256':sha(archive),'files':len(records)};print(name,len(records),archive.stat().st_size,'bytes',flush=True)
    manifest['elapsed_seconds']=time.monotonic()-start;(dest/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    (dest/'SHA256SUMS').write_text(''.join(v['sha256']+'  '+k+'\n' for k,v in manifest['archives'].items())+sha(dest/'MANIFEST.json')+'  MANIFEST.json\n')
    (dest/'COMPLETE.json').write_text(json.dumps({'verified_archives':2,'manifest_sha256':sha(dest/'MANIFEST.json'),'seconds':manifest['elapsed_seconds']},indent=2));print('COMPLETE',dest,flush=True)
if __name__=='__main__':main()
