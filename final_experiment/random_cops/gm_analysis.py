"""Explicit, bounded joint-StatePrep synthesis and resource estimation."""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT/'final_experiment/random_cops'
CACHE = HERE/'results/gm_resource_estimates'


def identity(instance, gate_sets):
    return hashlib.sha256(json.dumps(dict(instance=instance, gate_sets=gate_sets,
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [ROOT/'core/gm_qaoa.py', ROOT/'core/resource_estimation.py', Path(__file__)]}),
        sort_keys=True).encode()).hexdigest()


def _job(connection, instance, gate_sets):
    try:
        import resource
        import pennylane.estimator as qre
        from core.gm_qaoa import GMQAOA
        from core import resource_estimation as re
        from .resource_analysis import _row
        start = time.perf_counter()
        model = GMQAOA(instance['Q'], instance['feasible_mask'])
        model.synthesize()
        def prep():
            for op in model.operations:
                if op.name in ('RY','RZ','CNOT'):
                    getattr(qre,op.name)(wires=list(op.wires))
                elif op.name != 'GlobalPhase':
                    raise ValueError(op.name)
        def layer():
            re._qre_cost_layer(model.problem_ham)
            prep()  # Inverse has identical decomposed resource counts.
            re._qre_grover_reflection_on(model.all_wires)
            prep()
        rows = []
        start_estimate = time.perf_counter()
        for name in gate_sets:
            sp = re._run_estimate(prep, re.GATE_SETS[name])
            repeat = re._run_estimate(layer, re.GATE_SETS[name])
            for depth in [1,5]:
                rows.append(_row(instance,'GM-QAOA',name,depth,
                    sp.add_series(repeat.multiply_series(depth)),model.n_total,0))
        connection.send(dict(rows=rows, preparation=model.preparation_metrics,
            estimation_seconds=time.perf_counter()-start_estimate,
            total_seconds=time.perf_counter()-start,
            process_peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    except Exception:
        import traceback
        connection.send(dict(error=traceback.format_exc()))
    finally:
        connection.close()


def load_resources(manifest_path, cache=CACHE):
    rows = []
    for instance in json.loads(Path(manifest_path).read_text())['instances']:
        path = Path(cache)/f"{instance['id']}.json"
        if not path.exists(): continue
        saved=json.loads(path.read_text())
        if saved.get('identity') != identity(instance,saved.get('gate_sets',[])):
            continue  # Never mix stale resource counts into new runs.
        rows.extend(saved.get('rows',[]))
    return pd.DataFrame(rows)


def main():
    import argparse
    from .storage import write_json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=HERE/'artifacts/manifest.json')
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('--limit',type=int,default=3,help='0 means all 500; default tests small/middle/large sizes')
    p.add_argument('--timeout',type=float,default=120.,help='Hard wall-clock limit per isolated preparation/resource task')
    p.add_argument('--gate-sets',nargs='+',choices=['nisq','ftqc'],default=['nisq','ftqc'])
    args=p.parse_args()
    if args.limit < 0 or args.timeout <= 0:p.error('Invalid bounds')
    instances=json.loads(args.manifest.read_text())['instances']
    ordered=sorted(instances,key=lambda x:(x['n_x'],x['id']))
    if args.limit:
        import numpy as np
        instances=[ordered[i] for i in np.linspace(0,len(ordered)-1,min(args.limit,len(ordered)),dtype=int)]
    args.cache.mkdir(parents=True,exist_ok=True)
    failed = 0
    ctx=mp.get_context('spawn')
    for instance in instances:
        path=args.cache/f"{instance['id']}.json"
        key=identity(instance,args.gate_sets)
        if path.exists() and json.loads(path.read_text()).get('identity')==key:continue
        receive,send=ctx.Pipe(duplex=False)
        process=ctx.Process(target=_job,args=(send,instance,args.gate_sets));process.start();send.close()
        try:
            if receive.poll(args.timeout):
                try:result=receive.recv()
                except EOFError:result={'error':'Preparation subprocess exited without results'}
            else:result={'error':f'Exceeded {args.timeout}s preparation/resource wall limit'}
        finally:
            if process.is_alive():process.terminate()
            process.join();receive.close()
        if 'error' in result:
            failed += 1
            write_json(path.with_suffix('.failure.json'),dict(instance_id=instance['id'], identity=key, timeout=args.timeout, gate_sets=args.gate_sets, **result))
            print(instance['id'],result['error'],flush=True)
        else:
            write_json(path,dict(identity=key,gate_sets=args.gate_sets,**result))
            print(instance['id'],result['preparation'], 'estimate seconds',result['estimation_seconds'],flush=True)
        frame=load_resources(args.manifest,args.cache)
        if not frame.empty:
            temporary=args.cache/'gm_circuit_resources.csv.tmp';frame.to_csv(temporary,index=False)
            temporary.replace(args.cache/'gm_circuit_resources.csv')

    return int(failed > 0)


if __name__=='__main__':raise SystemExit(main())
