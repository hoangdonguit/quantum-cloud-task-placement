"""Read actual input weight dimensions of all locked main models; no inference."""
import base64
import cloudpickle
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]


def main():
    root=ROOT/'results/rebuild_20261123_mqt_v3'
    lock=json.loads((root/'FINAL_LOCK.json').read_text())
    selected=json.loads((root/'MODEL_SELECTION.json').read_text())['selected']
    rows=[]
    for identity,item in lock['models'].items():
        job=json.loads((root/item['job']).read_text())
        model=root/item['model']
        assert hashlib.sha256(model.read_bytes()).hexdigest()==item['sha256']
        expected=8+10*len(job['config']['env']['node_names'])
        active=job['config']['algos'][job['algorithm']]
        assert all(active[key]==value for key,value in selected[job['algorithm']].items())
        assert job['config']['env']['observation_version']=='compact58-v1'
        if job['algorithm']=='PPO':
            with ZipFile(model) as archive:
                state=torch.load(io.BytesIO(archive.read('policy.pth')),map_location='cpu',weights_only=True)
                saved=json.loads(archive.read('data'))
            for key,value in active.items():
                if key in ['kind','net_arch']:continue
                observed=saved[key]
                if isinstance(observed,dict) and ':serialized:' in observed:
                    schedule=cloudpickle.loads(base64.b64decode(observed[':serialized:']))
                    assert all(schedule(progress)==value for progress in [1.,.5,0.]),(identity,key,value)
                else:assert observed==value,(identity,key,observed,value)
            assert saved['num_timesteps']==job['config']['train']['timesteps']
            assert [state['mlp_extractor.policy_net.0.weight'].shape[0],state['mlp_extractor.policy_net.2.weight'].shape[0]]==active['net_arch']
            actual=int(state['mlp_extractor.policy_net.0.weight'].shape[1])
            assert int(state['mlp_extractor.value_net.0.weight'].shape[1])==expected
        else:
            payload=torch.load(model,map_location='cpu',weights_only=False)
            actual=int(payload['state']['body.0.weight'].shape[1])
            assert int(payload['obs_dim'])==actual
            assert payload['hp']=={key:value for key,value in active.items() if key!='kind'}
        assert actual==expected,(identity,expected,actual)
        rows.append({'case':job['case'],'algorithm':job['algorithm'],'training_seed':job['seed'],
                     'expected_input':expected,'actual_tensor_input':actual,'model_sha256':item['sha256']})
    assert len(rows)==630
    out=ROOT/'results_summary/report_review_20261202'
    pd.DataFrame(rows).to_csv(out/'CHECKPOINT_TENSOR_DIMENSIONS.csv',index=False,lineterminator='\n')
    record={'models':630,'all_actual_input_tensors_match_compact58':True,'all_saved_hyperparameters_match_active_job_config_and_validation_selection':True,'ppo_saved_timesteps_match_job_budget':210,
            'scope':'All actual first-layer input tensors, saved hyperparameters, active job config/validation selection and model hashes. PPO saved timesteps checked; DQN step count remains STATUS evidence. No full model instantiation or inference.',
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'lock_sha256':hashlib.sha256((root/'FINAL_LOCK.json').read_bytes()).hexdigest()}
    (out/'CHECKPOINT_TENSOR_AUDIT.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    main()
