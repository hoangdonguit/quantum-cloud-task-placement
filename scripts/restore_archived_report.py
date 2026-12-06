"""List or restore the SHA-verified historical reports/tools into a new tree."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--list',action='store_true');parser.add_argument('--destination',type=Path);args=parser.parse_args()
    rows=list(csv.DictReader((ROOT/'docs/history/REPORT_ARCHIVE.csv').open()))
    if args.list:
        for row in rows:print(row['old_path'],'->',row['archive_path'])
    if not args.destination:return
    dest=args.destination.expanduser().resolve()
    if dest.exists():raise FileExistsError('Choose an absent directory, never overwrite a live repository')
    for row in rows:
        name=Path(row['old_path'])
        if name.is_absolute() or '..' in name.parts:raise ValueError('Unsafe path')
        p=Path(row['archive_path'])
        if not p.is_file():raise FileNotFoundError('Archive not available on this machine: '+str(p))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],row['old_path']
    dest.mkdir(parents=True)
    for row in rows:
        p=dest/row['old_path'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(row['archive_path'],p);assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    print('Restored',len(rows),'historical files with verified SHA256. This is not a full experiment restore:',dest)
if __name__=='__main__':main()
