"""Verify both saved public 500-COP calibrated linear-ramp datasets."""
from pathlib import Path
import json
import numpy as np
from core.storage import digest
from experiments.paper_reproduction import load_paper_data
from experiments.gate_budget.budgets import budget_table
from .analysis import load_results
from .schedule import linear_angles, native_beta_factor

ROOT = Path(__file__).resolve().parents[2]


def main():
    data = load_paper_data(ROOT)
    refs = {r['id']: r for r in data.manifest['instances']}
    maximum_error = 0.
    for folder, reference, depth in [('linear_ramp_qaoa_p1', 'QAOA+', 1),
                                     ('linear_ramp_gm_p5', 'GM-QAOA', 5)]:
        budgets = budget_table(reference_depths=(depth,), reference_method=reference)
        budgets = budgets.loc[budgets.method.eq('pcqaoa_stateprep')]
        output = ROOT / 'experiments/results' / folder
        directory = output / 'pcqaoa_stateprep'
        run = json.loads((directory / 'run.json').read_text())
        assert run['identifier'] == digest({k: v for k, v in run.items() if k != 'identifier'})
        frame, progress = load_results(output, budgets, refs)
        assert len(frame) == 500 and frame.instance_id.is_unique
        assert (progress.Remaining == 0).all()
        for row in frame.to_dict('records'):
            task = directory / row['instance_id']
            assert json.loads((task / 'status.json').read_text())['status'] == 'complete'
            a = json.loads((task / 'angles.json').read_text())
            angles = np.asarray(a['angles'])
            np.testing.assert_allclose(angles, linear_angles(row['target_depth'],
                run['config']['delta_gamma'], run['config']['delta_beta'], row['cost_normalization']), atol=1e-14)
            factors = np.array([native_beta_factor(k) for k in a['mixer_kinds']])
            np.testing.assert_allclose(a['native_mixer_angles'], angles[:, 1, None] * factors)
            d = json.loads((task / 'distribution.json').read_text())
            p, counts = np.asarray(d['probabilities']), np.asarray(d['counts'])
            maximum_error = max(maximum_error, abs(p.sum() - 1))
            assert abs(p.sum() - 1) < 1e-12 and np.all(p >= 0)
            assert counts.sum() == 10000 and np.all(counts >= 0)
            optimal = refs[row['instance_id']]['optimal_indices']
            feasible = np.asarray(refs[row['instance_id']]['feasible_mask'], bool)
            np.testing.assert_allclose([p[optimal].sum(), p[feasible].sum(),
                counts[optimal].sum()/10000, counts[feasible].sum()/10000],
                [row['exact_p_optimal'], row['exact_p_feasible'], row['p_optimal'], row['p_feasible']], atol=1e-12)
        print(f'{folder}: 500/500 complete; angles, native conventions and distributions verified.')
    print(f'PASS: maximum probability normalization error {maximum_error:.3g}.')


if __name__ == '__main__':
    main()
