"""Package a prepared evidence directory; verify extracted bytes and internal paths.

Only touches the prepared bundle and its own temporary extraction directory.
Never edits scientific artifacts, documents, or raw data.
"""
import argparse,datetime,hashlib,json,re,shutil,subprocess,sys,tempfile,zipfile
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--zip',type=Path,required=True);args=parser.parse_args();root=args.bundle.resolve();target=args.zip.resolve()
    if target.exists():raise FileExistsError('Choose a new ZIP: '+str(target))
    exclude={'MANIFEST.json','ZIP_CHECK.json','SHA256SUMS','build_current_report_before_guard.py'}
    files=[p for p in root.rglob('*') if p.is_file() and p.name not in exclude and p.suffix not in ['.zip','.pyc'] and '_zip_restore_check' not in p.parts and not (p.parent==root/'scripts' and p.name in ['assemble_bundle.py','finalize_bundle.py'])]
    manifest={'bundle_version':'evidence_inventory_20261203_v2','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'analysis_versions':json.loads((root/'metadata/ANALYSIS_VERSION.json').read_text()),'external_dependencies':'Original repo raw/JOB/source in metadata/SOURCE_INPUTS.json; no checkpoint needed for table analysis','regeneration_command':'python scripts/generate_additional_tables.py --repo /path/to/repo --base-tables tables --out /new/output','files':{str(p.relative_to(root)):sha(p) for p in sorted(files)}}
    (root/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');files.append(root/'MANIFEST.json')
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for p in sorted(files):archive.write(p,p.relative_to(root))
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist())=={str(p.relative_to(root)) for p in files}
        assert not any(name.startswith('/') or '..' in Path(name).parts for name in archive.namelist())
        for name,h in manifest['files'].items():assert hashlib.sha256(archive.read(name)).hexdigest()==h,name
        with tempfile.TemporaryDirectory(prefix='_zip_restore_check_',dir=root) as directory:
            dest=Path(directory);archive.extractall(dest);subprocess.run([sys.executable,str(dest/'scripts/verify_package.py'),str(dest)],check=True)
            errors=[]
            for p in dest.glob('*.md'):
                for name in re.findall(r'`((?:tables|metadata|scripts|figures)/[^`\n]+)`',p.read_text()):
                    if name.endswith('/') or '<' in name or ' ' in name:continue
                    if not (dest/name).exists():errors.append([p.name,name])
            assert not errors,errors
    result={'zip':target.name,'sha256':sha(target),'bytes':target.stat().st_size,'files':len(files),'csv_files':sum(p.suffix=='.csv' for p in files),'zip_test_passed':True,'empty_directory_extract_and_hash_verified':True,'internal_references_verified':True,'scope':'Bundle byte integrity and saved-data/CLI checks; not full model/training restoration'}
    (root/'ZIP_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');(root/'SHA256SUMS').write_text(result['sha256']+'  '+target.name+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
