"""Read-only phase preflight and source snapshot. No confirmation scores are opened."""
import argparse
import datetime
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from rebuild.factory import simulator as PlacementSim
from rebuild.io import atomic_json,sha
from scripts.rebuild import checked
from src.config import build_ladder


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',required=True);args=parser.parse_args();root,protocol=checked(args.root)
    manifest=json.loads((root/'corpus/MANIFEST.json').read_text());groups={name:set() for name in ['train','val','confirmation']};identities=set()
    for item in manifest.get('circuits', []):
        assert item['identity'] not in identities;identities.add(item['identity']);groups[item['split']].add((item['family'],item['width']))
    if manifest.get('kind') == 'legacy-mqt-features':
        groups = {name:set(map(tuple, values)) for name,values in manifest['family_width_groups'].items()}
    for a,b in [('train','val'),('train','confirmation'),('val','confirmation')]:assert not groups[a]&groups[b]
    cases=[];worst_resume=0
    for case in build_ladder(protocol['config']):
        counts={}
        for split in ['train','val']:
            first=PlacementSim(case['cfg']['env'],split,root/'corpus');second=PlacementSim(case['cfg']['env'],split,root/'corpus')
            one=first.make_workload(60000);two=second.make_workload(60000)
            np.testing.assert_array_equal(one[0],two[0]);np.testing.assert_array_equal(one[1],two[1]);first.reset(one)
            assert np.isfinite(first.obs()).all();counts[split]=len(first.allowed)
        capacity=max(protocol['config']['algos'][name]['buffer_size'] for name in ['DQN','DDQN3'])
        resume_bytes=capacity*(first.obs_dim*8+first.M+20);worst_resume=max(worst_resume,resume_bytes)
        cases.append({'case':case['name'],'eligible_circuits':counts,'observation_dim':first.obs_dim,'uncompressed_replay_bound_bytes':resume_bytes})
    available=psutil.virtual_memory().available;required=2*(3*worst_resume+500*1024**2)
    if available<required:raise RuntimeError(f'2workers need conservative {required}bytes, only{available}available')
    free=shutil.disk_usage(root).free
    if free<10*1024**3:raise RuntimeError('Reserve at least10GiB for pilot generations/raw')
    for name,digest in protocol['source']['files'].items():
        path=root/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():assert sha(path)==digest
        else:shutil.copy2(ROOT/name,path)
        assert sha(path)==digest
    record={'protocol_sha256':sha(root/'PROTOCOL.json'),'source_snapshot_verified':True,'qasm_identities':len(identities),'split_counts':manifest['counts'],'family_width_overlap':0,
            'cases':cases,'paired_workloads_verified':True,'confirmation_opened_for_scoring':False,'max_training_workers':2,'torch_BLAS_threads_per_worker':1,
            'available_ram_bytes':available,'conservative_active_worker_ram_bound_bytes':required,'disk_free_bytes':free,
            'checkpoint_policy':'lossless gzip1; latest2generations while active, latest1after validated completion; milestone inference weights/raw retained',
            'scope':'Pilot resource bound. Full-study disk/time must be extrapolated from observed100k/300k checkpoints, not this worst-case transient bound.',
            'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    atomic_json(root/'PREFLIGHT.json',record);print(json.dumps({k:v for k,v in record.items() if k!='cases'},indent=2))


if __name__=='__main__':main()
