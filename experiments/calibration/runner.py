"""Run the fixed linear calibration stages to a separate output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
STAGES = ('screen', 'train', 'refine', 'wide', 'validation')


def read(path):
    return json.loads(Path(path).read_text())


def inputs():
    import pandas as pd
    from core.storage import digest
    manifest = read(EXPERIMENTS / 'artifacts/manifest.json')
    if digest(manifest['instances']) != manifest['hash']:
        raise ValueError('Manifest checksum mismatch')
    specs = pd.read_csv(HERE / 'inputs/candidates.csv', float_precision='round_trip').to_dict('records')
    if any(s['shape'] != 'linear' for s in specs):
        raise ValueError('Only linear schedules are permitted')
    return manifest, {s['id']: s for s in specs}, read(EXPERIMENTS / 'linear_ramp/calibration_split.json'), read(HERE / 'inputs/stage_candidates.json'), {b['instance_id']: b for b in read(HERE / 'inputs/budgets.json')}


def ranking(output, selection):
    import pandas as pd
    rows = []
    for iid in selection['instances']:
        record = read(output / iid / 'result.json')
        if {r['strategy'] for r in record['rows']} != {s['id'] for s in selection['candidates']}:
            raise ValueError(f'Incomplete candidate coverage: {iid}')
        rows.extend(record['rows'])
    frame = pd.DataFrame(rows)
    table = frame.groupby('strategy').agg(mean=('exact_p_optimal', 'mean'), count=('exact_p_optimal', 'size')).reset_index()
    table = table.sort_values(['mean', 'strategy'], ascending=[False, True])
    frame.to_csv(output / 'observations.csv', index=False)
    table.to_csv(output / 'ranking.csv', index=False)
    pd.DataFrame([{k: v for k, v in read(output / iid / 'result.json').items() if k != 'rows'} for iid in selection['instances']]).to_csv(output / 'results.csv', index=False)
    return table


def stage_selection(stage, output, manifest, specs, split, cohorts):
    import pandas as pd
    train = [x['id'] for x in manifest['instances'] if split['groups'][x['vcg_id']] == 'train']
    if stage == 'screen':
        ids, chosen = split['screening'], sorted(cohorts[stage])
    elif stage == 'train':
        ids, chosen = train, pd.read_csv(output / 'screen/ranking.csv').strategy.head(16).tolist()
    elif stage in ('refine', 'wide'):
        ids, chosen = train, sorted(cohorts[stage])
    else:
        frame = pd.concat([pd.read_csv(output / s / 'observations.csv') for s in ('train', 'refine', 'wide')]).drop_duplicates(['instance_id', 'strategy'])
        table = frame.groupby('strategy').exact_p_optimal.agg(['mean', 'count']).reset_index()
        chosen = table[table['count'] == len(train)].sort_values(['mean', 'strategy'], ascending=[False, True]).strategy.head(6).tolist()
        ids = [x['id'] for x in manifest['instances'] if split['groups'][x['vcg_id']] == 'validation']
    return dict(stage=stage, instances=ids, candidates=[specs[k] for k in chosen])


def provenance(output, config, manifest_hash):
    from core.storage import digest, environment, write_json
    root = EXPERIMENTS.parent
    paths = [*HERE.glob('*.py'), *HERE.glob('inputs/*'), *root.glob('core/*.py'), EXPERIMENTS / 'gate_budget/simulator.py', EXPERIMENTS / 'gate_budget/studies.py', EXPERIMENTS / 'linear_ramp/simulator.py', EXPERIMENTS / 'linear_ramp/schedule.py', EXPERIMENTS / 'linear_ramp/calibration_split.json']
    source = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
    run = dict(config=config, manifest_hash=manifest_hash, source=source, environment=environment())
    run['identifier'] = digest(run)
    path = output / 'run.json'
    if path.exists() and read(path).get('identifier') != run['identifier']:
        raise ValueError('Inputs, source or environment changed; use a new output directory')
    write_json(path, run)
    return run['identifier']


def _run_task(job):
    import numpy as np
    from core.storage import digest, write_json
    from experiments.gate_budget.simulator import Simulator
    from experiments.gate_budget.studies import metrics, seed_for
    from .schedules import normalizers, angles
    from .evaluate import evaluate
    x, candidates, budget, output, run_id, test = job
    task = Path(output) / x['id']
    task.mkdir(parents=True, exist_ok=True)
    identity = digest([run_id, x['id'], candidates, budget])
    if (task / 'result.json').exists():
        if read(task / 'result.json')['identity'] != identity:
            raise ValueError('Task identity mismatch')
        return x['id']
    write_json(task / 'status.json', dict(status='running', identity=identity))
    started = time.perf_counter()
    try:
        sim = Simulator(x, 'pcqaoa_stateprep', HERE / 'unused.pkl')
        prepare = time.perf_counter() - started
        scales = normalizers(sim)
        depth = budget['target_depth']
        prior_wall = 0.
        if test:
            from types import MethodType
            def mix(self, state, beta):
                for op in self.operations:
                    factor = {'rx': -2., 'xy': 1., 'grover': np.pi * candidates[0]['grover_gap']}[op[0]]
                    state = self._operation(state, op, beta * factor)
                return state
            sim.mixer = MethodType(mix, sim)
            schedule = angles(candidates[0], depth, scales[candidates[0]['normalization']])
            begin = time.perf_counter()
            state = sim.state(schedule)
            forward = time.perf_counter() - begin
            p = (abs(state)**2).reshape(1 << x['n_x'], -1).sum(axis=1)
            p /= p.sum()
            counts = np.random.default_rng(seed_for(19, x['id'], depth)).multinomial(10000, p)
            result = dict(**metrics(counts / 10000, x), **{'exact_' + k: v for k, v in metrics(p, x).items()}, depth=depth, budget=budget, forward_seconds=forward)
            write_json(task / 'angles.json', dict(candidate=candidates[0], angles=schedule, normalizers=scales))
            write_json(task / 'distribution.json', dict(probabilities=p, counts=counts))
        else:
            partial = task / 'checkpoint.json'
            saved = read(partial) if partial.exists() else dict(identity=identity, rows=[])
            if saved['identity'] != identity:
                raise ValueError('Checkpoint identity mismatch')
            rows = saved['rows']
            prior_wall = saved.get('wall_seconds', 0.)
            prepare += saved.get('prepare_seconds', 0.)
            done = {r['strategy'] for r in rows}
            pending = [s for s in candidates if s['id'] not in done]
            batch = max(1, min(24, 16 * 1024 * 1024 // (16 * (1 << sim.n))))
            for start in range(0, len(pending), batch):
                from experiments.gate_budget import runtime
                if runtime.STOP is not None and runtime.STOP.is_set():
                    raise InterruptedError('Stopped at candidate-batch boundary')
                begin = time.perf_counter()
                new = evaluate(sim, pending[start:start + batch], depth, scales, x)
                elapsed = time.perf_counter() - begin
                rows.extend(dict(r, instance_id=x['id'], depth=depth, batch_seconds=elapsed, batch_size=len(new)) for r in new)
                write_json(partial, dict(identity=identity, rows=rows, prepare_seconds=prepare, wall_seconds=prior_wall + time.perf_counter() - started))
            result = dict(rows=rows)
        result.update(identity=identity, instance_id=x['id'], workflow='test' if test else 'calibration', n_x=x['n_x'], n_slack=sim.model.n_slack, prepare_seconds=prepare, wall_seconds=prior_wall + time.perf_counter() - started)
        write_json(task / 'result.json', result)
        write_json(task / 'status.json', dict(status='complete', identity=identity))
        (task / 'checkpoint.json').unlink(missing_ok=True)
        return x['id']
    except BaseException as exc:
        write_json(task / 'status.json', dict(status='interrupted' if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else 'failed', identity=identity))
        raise


def worker(job):
    from experiments.gate_budget import runtime
    try:
        return _run_task(job)
    finally:
        if runtime.SLOTS is not None:
            runtime.SLOTS.put(runtime.SLOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'select', 'test'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=['all', *STAGES], default='all')
    parser.add_argument('--candidate', default='best')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error('Workers and threads must be positive')
    output = args.output.resolve()
    if output == (HERE / 'results').resolve() or (HERE / 'results').resolve() in output.parents:
        parser.error('Published results are read-only; choose a separate --output')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(args.threads)
    os.environ.setdefault('JAX_ENABLE_X64', 'true')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    from core.storage import write_json
    from experiments.gate_budget.runtime import output_lock, physical_cpus, initialize_worker
    manifest, specs, split, cohorts, budgets = inputs()
    instances = {x['id']: x for x in manifest['instances']}
    with output_lock(output):
        if args.action == 'select':
            import pandas as pd
            table = pd.read_csv(output / 'validation/ranking.csv')
            candidate = table.iloc[0].strategy if args.candidate == 'best' else args.candidate
            if candidate not in set(table.strategy):
                raise ValueError('Select a validation-evaluated candidate')
            selected = dict(candidate=specs[candidate], validation_sha256=hashlib.sha256((output / 'validation/observations.csv').read_bytes()).hexdigest())
            p = output / 'selected_schedule.json'
            if p.exists() and read(p) != selected:
                raise ValueError('Selection is frozen; use a new output directory')
            write_json(p, selected)
            print('Frozen selection:', candidate)
            return
        stages = ['test'] if args.action == 'test' else (STAGES if args.stage == 'all' else [args.stage])
        for stage in stages:
            target = output / stage
            if stage == 'test':
                selected = read(output / 'selected_schedule.json')['candidate']
                ids = [x['id'] for x in manifest['instances'] if split['groups'][x['vcg_id']] == 'test']
                config = dict(stage='test', instances=ids, candidates=[selected])
            else:
                config = stage_selection(stage, output, manifest, specs, split, cohorts)
            run_id = provenance(target, config, manifest['hash'])
            write_json(target / 'selection.json', config)
            jobs = [(instances[i], config['candidates'], budgets[i], str(target), run_id, stage == 'test') for i in config['instances']]
            context = mp.get_context('spawn')
            cpus = physical_cpus()
            workers = min(args.workers, len(cpus), len(jobs))
            threads = min(args.threads, max(1, len(cpus) // workers))
            slots, stop = context.Queue(), context.Event()
            for i in range(workers):
                slots.put(cpus[i * threads:(i + 1) * threads])
            with ProcessPoolExecutor(max_workers=workers, mp_context=context, max_tasks_per_child=1, initializer=initialize_worker, initargs=(slots, stop, threads)) as pool:
                for iid in pool.map(worker, jobs):
                    print(stage, iid, 'complete', flush=True)
            if stage != 'test':
                print(ranking(target, config).to_string(index=False))
            else:
                import pandas as pd
                pd.DataFrame([read(target / i / 'result.json') for i in config['instances']]).to_csv(target / 'results.csv', index=False)
        if args.action == 'run':
            print('Calibration complete. Select on validation before running the held-out test.')


if __name__ == '__main__':
    main()
