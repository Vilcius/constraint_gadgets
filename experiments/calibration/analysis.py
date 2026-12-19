"""Summarize and verify saved calibration records without launching calibration."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from core.storage import digest
from experiments.gate_budget.studies import metrics
from .runner import HERE, STAGES, inputs, read, stage_selection


def verify(results, replay=False):
    from .evaluate import evaluate
    from .schedules import normalizers
    manifest, specs, split, cohorts, budgets = inputs()
    instances = {x['id']: x for x in manifest['instances']}
    total = 0
    for stage, count, candidates in [('screen', 60, 175), ('train', 300, 16), ('refine', 300, 46), ('wide', 300, 91), ('validation', 100, 6)]:
        folder = results / stage
        selected = read(folder / 'selection.json')
        expected = stage_selection(stage, results, manifest, specs, split, cohorts)
        for key in ('instances', 'candidates'):
            if selected[key] != expected[key]:
                raise ValueError(f'{stage}: incorrect {key}')
        if len(selected['instances']) != count or len(selected['candidates']) != candidates:
            raise ValueError(f'{stage}: incorrect stage size')
        run = read(folder / 'run.json')
        if run['manifest_hash'] != manifest['hash']:
            raise ValueError('Manifest mismatch')
        run_id = run.get('identifier', run.get('identity'))
        if 'protocol' in run:
            historical = {k: run[k] for k in ('protocol', 'specification', 'manifest_hash', 'source', 'environment')}
            if digest(historical) != run_id:
                raise ValueError('Historical generating identity mismatch')
        rows = []
        by_id = {}
        for iid in selected['instances']:
            task = folder / iid
            record = read(task / 'result.json')
            status = read(task / 'status.json')
            if status['status'] != 'complete' or status['identity'] != record['identity']:
                raise ValueError(f'Incomplete task: {task}')
            if {r['strategy'] for r in record['rows']} != {s['id'] for s in selected['candidates']} or len(record['rows']) != candidates:
                raise ValueError(f'Candidate coverage mismatch: {task}')
            if 'protocol' in run:
                expected_id = digest([run_id, iid, dict(candidates=selected['candidates'], depth=budgets[iid]['target_depth'])])
                if record['identity'] != expected_id:
                    raise ValueError('Historical task identity mismatch')
            for row in record['rows']:
                if row['instance_id'] != iid or row['depth'] != budgets[iid]['target_depth']:
                    raise ValueError('Instance or budget mismatch')
            rows.extend(record['rows'])
            by_id[iid] = record['rows']
        frame = pd.DataFrame(rows)
        for field in ['p_optimal', 'p_feasible', 'ar_feas', 'exact_p_optimal', 'exact_p_feasible', 'exact_ar_feas']:
            if not np.isfinite(frame[field]).all() or not frame[field].between(-1e-12, 1 + 1e-12).all():
                raise ValueError(f'Invalid metric: {field}')
        saved = pd.read_csv(folder / 'observations.csv', float_precision='round_trip')
        keys = ['instance_id', 'strategy']
        pd.testing.assert_frame_equal(frame.sort_values(keys).reset_index(drop=True)[saved.columns], saved.sort_values(keys).reset_index(drop=True), check_dtype=False, atol=1e-12, rtol=1e-12)
        computed = frame.groupby('strategy').agg(mean=('exact_p_optimal', 'mean'), count=('exact_p_optimal', 'size')).reset_index().sort_values(['mean', 'strategy'], ascending=[False, True]).reset_index(drop=True)
        ranking = pd.read_csv(folder / 'ranking.csv', float_precision='round_trip')
        pd.testing.assert_frame_equal(computed, ranking, check_dtype=False, atol=1e-12, rtol=1e-12)
        total += len(frame)
        print(f'{stage}: {count} COPs, {candidates} candidates, {len(frame)} evaluations verified')
        if replay:
            from experiments.gate_budget.simulator import Simulator
            # Include each overlap level, slack and the deepest selected COP.
            ids = selected['instances']
            chosen = {ids[0], max(ids, key=lambda i: budgets[i]['target_depth'])}
            for o in (0, 1, 2):
                chosen.update(next(([i] for i in ids if instances[i]['o'] == o), []))
            chosen.update(next(([i] for i in ids if instances[i]['n_slack_pcqaoa'] > 0), []))
            for iid in sorted(chosen):
                sim = Simulator(instances[iid], 'pcqaoa_stateprep', HERE / 'unused.pkl')
                candidates_to_test = [selected['candidates'][i] for i in sorted({0, len(selected['candidates']) // 2, len(selected['candidates']) - 1})]
                new = evaluate(sim, candidates_to_test, budgets[iid]['target_depth'], normalizers(sim), instances[iid])
                old = {r['strategy']: r for r in by_id[iid]}
                for row in new:
                    for field in ['p_optimal', 'p_feasible', 'ar_feas', 'exact_p_optimal', 'exact_p_feasible', 'exact_ar_feas', 'expected_penalized_energy']:
                        np.testing.assert_allclose(row[field], old[row['strategy']][field], atol=2e-10, rtol=2e-10)
    selected = read(results / 'selected_schedule.json')
    rank = pd.read_csv(results / 'validation/ranking.csv')
    if selected['candidate'] != specs[rank.iloc[0].strategy]:
        raise ValueError('Frozen selection is not the validation winner')
    checksum = hashlib.sha256((results / 'validation/observations.csv').read_bytes()).hexdigest()
    if selected['validation_sha256'] != checksum:
        raise ValueError('Selection checksum mismatch')
    test_ids = {x['id'] for x in manifest['instances'] if split['groups'][x['vcg_id']] == 'test'}
    if {p.parent.name for p in (results / 'test').glob('final_*/result.json')} != test_ids:
        raise ValueError('Held-out coverage mismatch')
    run = read(results / 'test/run.json')
    run_id = run.get('identifier', run.get('identity'))
    if run['manifest_hash'] != manifest['hash']:
        raise ValueError('Test manifest mismatch')
    if 'protocol' in run:
        if digest({k: run[k] for k in ('protocol', 'specification', 'manifest_hash', 'source', 'environment')}) != run_id:
            raise ValueError('Test generating identity mismatch')
    rows = []
    for iid in sorted(test_ids):
        task = results / 'test' / iid
        row = read(task / 'result.json')
        status = read(task / 'status.json')
        if status['status'] != 'complete' or status['identity'] != row['identity']:
            raise ValueError('Test status mismatch')
        if 'protocol' in run:
            payload = dict(depth=budgets[iid]['target_depth'], budget=budgets[iid], candidate=selected['candidate'])
            if row['identity'] != digest([run_id, iid, payload]):
                raise ValueError('Test task identity mismatch')
        dist = read(task / 'distribution.json')
        p, counts = np.array(dist['probabilities']), np.array(dist['counts'])
        if not np.isfinite(p).all() or (p < 0).any() or abs(p.sum() - 1) > 1e-12 or counts.sum() != 10000 or (counts < 0).any():
            raise ValueError('Invalid test distribution')
        for prefix, values in [('', counts / 10000), ('exact_', p)]:
            for key, value in metrics(values, instances[iid]).items():
                np.testing.assert_allclose(row[prefix + key], value, atol=1e-12)
        a = read(task / 'angles.json')
        from .schedules import angles
        scale = a['normalizers'][selected['candidate']['normalization']]
        np.testing.assert_allclose(a['angles'], angles(selected['candidate'], budgets[iid]['target_depth'], scale), atol=1e-14)
        if a['candidate'] != selected['candidate']:
            raise ValueError('Test schedule mismatch')
        if replay and iid in sorted(test_ids)[:2]:
            from .evaluate import states
            from experiments.gate_budget.simulator import Simulator
            sim = Simulator(instances[iid], 'pcqaoa_stateprep', HERE / 'unused.pkl')
            state = states(sim, [selected['candidate']], budgets[iid]['target_depth'], normalizers(sim))[0]
            replayed = (abs(state)**2).reshape(1 << instances[iid]['n_x'], -1).sum(axis=1)
            np.testing.assert_allclose(replayed / replayed.sum(), p, atol=2e-10)
        rows.append(row)
    test = pd.DataFrame(rows)
    saved = pd.read_csv(results / 'test/results.csv', float_precision='round_trip')
    for key in ['p_optimal', 'p_feasible', 'ar_feas', 'exact_p_optimal', 'exact_p_feasible', 'exact_ar_feas']:
        np.testing.assert_allclose(test.sort_values('instance_id')[key], saved.sort_values('instance_id')[key], atol=1e-12)
    print('Selection:', selected['candidate']['id'], 'validation exact P(opt):', rank.iloc[0]['mean'])
    print('Held-out test means:', test[['ar_feas', 'p_feasible', 'p_optimal', 'exact_p_optimal']].mean().to_dict())
    print(f'PASS: {total} calibration evaluations and {len(test)} held-out COPs verified.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--replay', action='store_true', help='Also replay representative saved candidates; no optimization')
    args = parser.parse_args()
    if args.verify or args.replay:
        verify(args.results, replay=args.replay)
    else:
        for stage in STAGES:
            frame = pd.read_csv(args.results / stage / 'ranking.csv')
            print(stage, len(frame), 'candidates; best:', frame.iloc[0].to_dict())
        print('Frozen schedule:', read(args.results / 'selected_schedule.json')['candidate'])


if __name__ == '__main__':
    main()
