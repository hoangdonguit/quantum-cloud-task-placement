"""Verify saved paired-model bytes only, without loading or inferring a model."""
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo',type=Path,required=True)
parser.add_argument('--provenance',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
if args.out.exists():raise FileExistsError(args.out)
rows=json.loads(args.provenance.read_text());seen={}
for row in rows:
    for side in ['retrained','frozen']:
        name=row[side+'_model_project_path'];actual=hashlib.sha256((args.repo/name).read_bytes()).hexdigest()
        if actual!=row[side+'_model_sha256']:raise ValueError('Model SHA mismatch: '+name)
        seen[name]={'model_project_path':name,'sha256':actual,'verification':'File SHA only; no model load or inference'}
args.out.mkdir(parents=True)
pd.DataFrame(seen.values()).to_csv(args.out/'model_file_hash_verification.csv',index=False,lineterminator='\n')
(args.out/'PAIR_MODEL_HASH_CHECK.json').write_text(json.dumps({'pairs':len(rows),'unique_model_files_sha256_verified':len(seen),'no_model_load_or_inference':True},indent=2)+'\n')
print('PASS:',len(seen),'model SHA values; no load/inference')
