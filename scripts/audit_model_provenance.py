"""Verify local calibration and speed-table lineage without regenerating calibration.
Requires the read-only pinned upstream snapshot recorded in upstream_manifest.json.
"""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def literal(node):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='dict' and not node.args:
        return {x.arg:literal(x.value) for x in node.keywords}
    if isinstance(node,ast.Dict):return {literal(k):literal(v) for k,v in zip(node.keys,node.values)}
    return ast.literal_eval(node)

def assignment(path,name):
    tree=ast.parse(path.read_text())
    node=next(x for x in tree.body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id==name for y in x.targets))
    return literal(node.value)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=ROOT/'results_summary/finalization_20261118');a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
    manifest=json.loads((a.out/'upstream_manifest.json').read_text());snap=a.out/'upstream'
    for item in manifest['files']:
        assert hashlib.sha256((snap/item['path']).read_bytes()).hexdigest()==item['sha256']
    cal=json.loads((ROOT/'data/calibration.json').read_text())['nodes'];up=assignment(snap/'qsimpy/resources/IBMQNode.py','ibmq_systems');local=assignment(ROOT/'tools/make_calibration.py','SYSTEMS');checks=[];rows=[]
    provider={b.name:b for b in FakeProviderForBackendV2().backends()}
    units={'qubits':'qubit','qv':'dimensionless benchmark volume','clops':'QV circuit layers/s (benchmark throughput)','d1cps':'depth-1 layers/s (model throughput)','e_2q':'probability','e_1q':'probability','e_ro':'probability','t1_us':'microsecond','t2_us':'microsecond','dur_2q_ns':'nanosecond'}
    for name,n in cal.items():
        assert local[name]==up[name]=={k:n[k] for k in ['qubits','qv','clops']}
        assert n['d1cps']==n['clops']*19.95
        b=provider['fake_'+name];t=b.target;g=n['gate_2q'];vals={'e_2q':[p.error for p in t[g].values() if p is not None],'e_1q':[p.error for p in t['sx'].values() if p is not None],'e_ro':[t['measure'][(i,)].error for i in range(b.num_qubits)],'t1_us':[b.qubit_properties(i).t1*1e6 for i in range(b.num_qubits)],'t2_us':[b.qubit_properties(i).t2*1e6 for i in range(b.num_qubits)],'dur_2q_ns':[p.duration*1e9 for p in t[g].values() if p is not None and p.duration]}
        calculated={k:float(np.median([x for x in v if x is not None and np.isfinite(x)])) for k,v in vals.items()};assert all(any(x is not None and np.isfinite(x) for x in v) for v in vals.values())
        err=max(abs(calculated[k]-n[k]) for k in calculated);assert err<1e-9,(name,err)
        path=Path(inspect.getfile(type(b)));jsonfiles=list(path.parent.glob('*.json'))
        checks.append({'name':name,'backend_class':type(b).__name__,'backend_module':str(path),'snapshot_files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in jsonfiles},'median_values':calculated,'max_absolute_error':err,'upstream_systems_match':True,'fallback_used':False})
        for k,unit in units.items():
            inherited=k in ['qubits','qv','clops'];source=f'QSimPy {manifest["commit"]}:IBMQNode.py:ibmq_systems' if inherited else 'IBMQNode.py:create_ibmq_node, then make_calibration.py;19.95 inherited' if k=='d1cps' else f'installed fake {name}, target/{g if k=="e_2q" else k}; median by tools/make_calibration.py'
            use={'qv':'Stored only: absent from scheduler observation/reward/runtime','clops':'static observation/clops3000; speed table input','d1cps':'exec=depth*shots/d1cps; runtime/queue/reward','qubits':'capacity mask and static observation','e_2q':'log proxy F and observation','e_1q':'log proxy F only','e_ro':'log proxy F and observation','t1_us':'stored; no direct scheduler runtime/reward term','t2_us':'observation only; no direct decoherence term','dur_2q_ns':'stored; not used in scheduler runtime'}[k]
            rows.append(dict(quantity=f'{name}.{k}',value=n[k],unit=unit,specific_source=source,code_use=use,evidence='upstream code lineage verified; actual per-device measurement/date not independently verified' if inherited and k!='qubits' else 'reproduced snapshot median; no new QPU measurement' if k not in ['qubits','d1cps'] else 'code verified'))
    rows.extend([dict(quantity='conversion factor',value=19.95,unit='depth-1 layers per QV layer (assumed common factor)',specific_source=f'QSimPy {manifest["commit"]} IBMQNode.py line72',code_use='multiplies all hard-coded CLOPS to D1CPS',evidence='code origin verified; exact physical derivation and transfer across devices/workloads unverified'),dict(quantity='runtime',value='depth*shots/D1CPS',unit='second (model)',specific_source='DRLQ III-B eq2; QSimPy QNode.py:get_estimated_execution_time/process_task',code_use='src/env.py:QCloudSim.__init__; FIFO step',evidence='formula inherited; model not calibrated for end-to-end cloud service')])
    pd.DataFrame(rows).to_csv(a.out/'model_quantities.csv',index=False)
    (a.out/'calibration_verification.json').write_text(json.dumps({'runtime_package':version('qiskit-ibm-runtime'),'upstream_commit':manifest['commit'],'calibration_sha256':hashlib.sha256((ROOT/'data/calibration.json').read_bytes()).hexdigest(),'checks':checks,'physical_measurement_in_this_study':False,'unresolved':'Upstream hard-coded speeds/QV/factor match; independent per-device measurement provenance and exact physical derivation of19.95 unverified.'},indent=2))
    print('PASS:10 node tables inherited exactly; snapshot medians reproduced without fallback; quantities',len(rows))
if __name__=='__main__':main()
