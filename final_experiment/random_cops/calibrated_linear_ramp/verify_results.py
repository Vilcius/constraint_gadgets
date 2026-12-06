"""Verify saved calibrated results and export the four-dataset summary."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from tuning.storage import digest,write_json
from .analysis import load_results
from .schedule import linear_angles,native_beta_factor
ROOT=Path(__file__).resolve().parents[3]

def main():
 summary=[];audits=[]
 for dataset in ['random_cops','extension']:
  root=ROOT/'final_experiment'/dataset;manifest=json.load(open(root/'artifacts/manifest.json'));refs={r['id']:r for r in manifest['instances']}
  for reference,suffix,legacy in [('qaoa_plus','','gate_budget_linear_ramp_mixer_scaled'),('gm_qaoa','_gm_p5','gate_budget_linear_ramp_gm_p5')]:
   output=root/f'results/gate_budget_linear_ramp_calibrated{suffix}';directory=output/'pcqaoa_stateprep';run=json.load(open(directory/'run.json'))
   assert run['identifier']==digest({k:v for k,v in run.items() if k!='identifier'})
   for filename,h in run['source'].items():assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==h,filename
   budgets=pd.DataFrame(run['budgets']);frame,progress=load_results(output,budgets,refs)
   assert len(frame)==len(refs)==500 and frame.instance_id.is_unique
   assert (progress.Remaining==0).all()
   maximum_research_error=0.;norm_error=0.
   research={}
   research_root=ROOT/'final_experiment/extension/ramp_research/results'
   if reference=='qaoa_plus' and research_root.exists():
    phases=['wide','validation','test_ablation'] if dataset=='random_cops' else ['extension_ablation']
    for phase in phases:
     for p in (research_root/phase).glob('*/results.json'):
      research.update({r['instance_id']:r for r in json.load(open(p))['rows'] if r['strategy']=='f34569b52bbe'})
   for row in frame.to_dict('records'):
    iid=row['instance_id'];task=directory/iid
    assert json.load(open(task/'status.json'))['status']=='complete'
    a=json.load(open(task/'angles.json'));angles=np.asarray(a['angles']);p=row['target_depth']
    np.testing.assert_allclose(angles,linear_angles(p,1.6,.9,row['cost_normalization']),atol=1e-15)
    factors=np.array([native_beta_factor(k) for k in a['mixer_kinds']]);np.testing.assert_allclose(a['native_mixer_angles'],angles[:,1,None]*factors[None,:])
    d=json.load(open(task/'distribution.json'));prob=np.asarray(d['probabilities']);counts=np.asarray(d['counts']);norm_error=max(norm_error,abs(prob.sum()-1))
    assert counts.sum()==10000 and counts.min()>=0 and np.all(prob>=0)
    optimal=refs[iid]['optimal_indices'];feasible=np.asarray(refs[iid]['feasible_mask'],bool)
    assert abs(prob[optimal].sum()-row['exact_p_optimal'])<1e-12
    assert abs(counts[optimal].sum()/10000-row['p_optimal'])<1e-12
    assert abs(prob[feasible].sum()-row['exact_p_feasible'])<1e-12
    assert row['grover_gap']==2 and row['compiled'] is False and row['compile_seconds']==row['optimize_seconds']==0
    if iid in research:
     for metric in ['p_optimal','p_feasible','ar_feas']:
      if research[iid]['exact_'+metric] is not None:
       error=abs(row['exact_'+metric]-research[iid]['exact_'+metric]);maximum_research_error=max(maximum_research_error,error)
       assert error<1e-10
      if research[iid][metric] is None:assert pd.isna(row[metric])
      else:assert row[metric]==research[iid][metric]
   audits.append(dict(dataset=dataset,reference=reference,completed=len(frame),source_hashes_verified=True,max_norm_error=norm_error,research_matches=len(research),maximum_research_error=maximum_research_error))
   for condition,records in [('Calibrated',frame.to_dict('records')),('Previous',[json.load(open(p)) for p in (root/f'results/{legacy}/pcqaoa_stateprep').glob('final_*/result.json')])]:
    if not records:continue
    for metric in ['p_optimal','p_feasible','ar_feas']:
     values=[r[metric] for r in records if r.get(metric) is not None];exact=[r.get('exact_'+metric) for r in records if r.get('exact_'+metric) is not None]
     summary.append(dict(dataset=dataset,reference=reference,condition=condition,metric=metric,N=len(values),sampled_mean=float(np.mean(values)),exact_mean=float(np.mean(exact)) if exact else None))
 pd.DataFrame(summary).to_csv(Path(__file__).with_name('selected_results_summary.csv'),index=False)
 write_json(Path(__file__).with_name('integration_audit.json'),dict(complete=True,runs=audits))
 print(pd.DataFrame(summary).query("metric=='p_optimal'").to_string(index=False))
 print('PASS: all four calibrated datasets complete; angles, native conventions, distributions, sources and research equivalence verified.')
if __name__=='__main__':main()
