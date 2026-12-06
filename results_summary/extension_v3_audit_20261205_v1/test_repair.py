"""Regression checks for audit-only repair. No simulation/inference."""
from pathlib import Path
import importlib.util,json,tempfile,unittest,hashlib
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('audited_summary',HERE/'audit_summary_v2.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class RepairTests(unittest.TestCase):
 def test_expected_file_count_is_not_fingerprint_list(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp)/'input';output=Path(temp)/'output';root.mkdir();output.mkdir();d=root/'short_evaluation/fixture';d.mkdir(parents=True);(root/'bank').mkdir();idx=np.array([[0]],dtype=np.int64);arrival=np.array([[0.]],dtype=float);np.savez(root/'bank/input.npz',indices=idx,arrival=arrival)
   j={'bank':'bank/input.npz','repeats':1,'policy':'fixture','case':'fixture','scenario':'fifo','seed':1};(d/'JOB.json').write_text(json.dumps(j));fp=hashlib.sha256(idx[0].tobytes()+arrival[0].tobytes()).hexdigest();pd.DataFrame([{'workload_index':0,'workload_seed':1,'repeat':0,'workload_sha256':fp,'score':0.}]).to_csv(d/'raw.csv',index=False);(d/'COMPLETE.json').write_text(json.dumps({'raw_sha256':m.sha(d/'raw.csv')}));m.OUTPUT=output
   self.assertFalse(m.cohort(root,'short',2));self.assertEqual(json.loads((output/'summary/short/AUDIT.json').read_text())['expected_files'],2)
 def test_degenerate_t_test_undefined(self):
  result=m.contrast(np.ones((10,5)),np.zeros((1,5)),7);self.assertTrue(np.isnan(result['p_seed_conditional']));self.assertEqual(result['p_for_holm'],1.);self.assertEqual(result['test_status'],'not_testable')
 def test_holm_slots(self):np.testing.assert_allclose(m.holm([.01,.04,1.]),[.03,.08,1.])
if __name__=='__main__':unittest.main()
