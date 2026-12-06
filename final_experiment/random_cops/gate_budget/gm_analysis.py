"""Read the GM-QAOA p=5 gate comparison without starting computation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .budgets import HERE, budget_table
from .studies import metrics


def load_gm_comparison(output=None):
    output = Path(output or HERE/'results/gate_budget/pcqaoa_stateprep_gm_qaoa_p5')
    budgets = budget_table(reference_depths=(5,), reference_method='GM-QAOA')
    budgets = budgets[budgets.method == 'pcqaoa_stateprep'].copy()
    manifest = json.loads((HERE/'artifacts/manifest.json').read_text())
    instances = {r['id']: r for r in manifest['instances']}
    sources = [output, HERE/'results/gate_budget/pcqaoa_stateprep_qaoa_p1',
               HERE/'results/uncompiled/pcqaoa_stateprep']
    timing_file = HERE/'results/gate_budget/reference_prefix_timings.json'
    historical = json.loads(timing_file.read_text()).get('pcqaoa_stateprep', {}) if timing_file.exists() else {}
    from ..calibrated_linear_ramp.analysis import load_results as load_ramps
    calibrated, _ = load_ramps(HERE/'results/gate_budget_linear_ramp_calibrated_gm_p5', budgets, instances)
    calibrated_by_id = {r['instance_id']:r for r in calibrated.to_dict('records')}
    rows, progress = [], []
    for budget in budgets.to_dict('records'):
        iid, target = budget['instance_id'], budget['target_depth']
        instance = instances[iid]
        baseline = HERE/'results/uncompiled/pcqaoa_stateprep'/iid/'depths.json'
        prefix = json.loads(baseline.read_text()) if baseline.exists() else []
        chosen = None
        comparison = output/iid/'comparison_gm_p5.json'
        if comparison.exists():
            record = json.loads(comparison.read_text())
            if record['target_depth'] != target or record['gate_budget'] != budget['gate_budget']:
                raise ValueError(f'Completed comparison budget mismatch: {iid}')
            origin = record['import_provenance']['directory']
            old_prefix = prefix if '/uncompiled/' in origin else historical.get(iid, [])
            if len(old_prefix) < min(5, target):
                raise ValueError(f'Missing timing prefix: {iid}')
            timing = record['imported_optimization_seconds'] + record['new_optimization_seconds']
            timing -= sum(float(r.get('optimize_seconds', 0)) for r in old_prefix if r['depth'] <= min(5, target))
            timing += sum(float(r.get('optimize_seconds', 0)) for r in prefix if r['depth'] <= min(5, target))
            chosen = dict(record, method='PC-QAOA', optimize_seconds=timing,
                          source=str(output), overlap_level=instance['o'])
            rows.append(chosen)
        for source in ([] if chosen else sources):
            metadata = source/'run.json'
            if not metadata.exists():
                continue
            run = json.loads(metadata.read_text())
            if run['manifest_hash'] != manifest['hash']:
                raise ValueError(f'Dataset mismatch: {source}')
            task = source/iid
            path = task/'depths'/f'depth_{target:05d}.json'
            if path.exists():
                record = json.loads(path.read_text())
                history = [json.loads(p.read_text()) for p in sorted((task/'depths').glob('depth_*.json'))
                           if int(p.stem[6:]) <= target]
            elif (task/'depths.json').exists():
                history = [r for r in json.loads((task/'depths.json').read_text()) if r['depth'] <= target]
                record = next((r for r in history if r['depth'] == target), None)
            else:
                continue
            if record is None or [r['depth'] for r in history] != list(range(1, target+1)):
                continue
            # Use current uncompiled prefix times for imported historical prefixes.
            timing = sum(float(r.get('optimize_seconds', 0)) for r in history if r['depth'] > 5)
            timing += sum(float(r.get('optimize_seconds', 0)) for r in prefix if r['depth'] <= min(5, target))
            chosen = dict(**budget, **metrics(np.asarray(record['counts'])/sum(record['counts']), instance))
            chosen.update(method='PC-QAOA', depth=target, optimize_seconds=timing,
                          source=str(source), overlap_level=instance['o'])
            rows.append(chosen)
            break
        status = output/iid/'status.json'
        state = json.loads(status.read_text()).get('status') if status.exists() else 'pending'
        progress.append(dict(instance_id=iid, target_depth=target,
                             status=('available' if chosen else state),
                             source=chosen['source'] if chosen else None))
        if iid in calibrated_by_id:
            record=calibrated_by_id[iid]
            rows.append(dict(record, method='PC-QAOA (Linear Ramp)', n_x=instance['n_x'],
                             overlap_level=instance['o']))
        gm = HERE/'results/uncompiled/gm_qaoa'/iid/'depths.json'
        if gm.exists():
            history = json.loads(gm.read_text())
            record = next((r for r in history if r['depth'] == 5), None)
            if record:
                rows.append(dict(instance_id=iid, method='GM-QAOA', n_x=instance['n_x'],
                                 regime=instance['regime'], overlap_level=instance['o'], depth=5,
                                 actual_gates=budget['gate_budget'],
                                 optimize_seconds=sum(float(r.get('optimize_seconds', 0)) for r in history if r['depth'] <= 5),
                                 **metrics(np.asarray(record['counts'])/sum(record['counts']), instance)))
    return budgets, pd.DataFrame(rows), pd.DataFrame(progress)
