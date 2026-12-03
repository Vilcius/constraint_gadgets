"""Recover initial-preparation gate counts from saved affine circuit counts.

This applies only to the fixed circuits whose estimates count A + p B, with
preparation A and a repeated cost-and-mixer layer B. Work-wire maxima are not
additive, so decomposition wires cannot be recovered this way.
"""
import numpy as np
import pandas as pd

GATE_METRICS = ['total_gates', 'one_qubit_gates', 'two_qubit_gates', 't_gates']


def initial_preparation_rows(resources):
    keys = ['instance_id', 'method', 'gate_set']
    rows = []
    for key, group in resources.groupby(keys, sort=False):
        if group.depth.duplicated().any():
            raise ValueError(f'Duplicate circuit estimates: {key}')
        by_depth = group.set_index('depth')
        if not {1, 5}.issubset(by_depth.index):
            continue
        one, five = by_depth.loc[1], by_depth.loc[5]
        row = dict(zip(keys, key))
        for field in ['n_x', 'regime', 'overlap_level', 'logical_qubits', 'slack_qubits']:
            if one[field] != five[field]:
                raise ValueError(f'Inconsistent instance metadata: {key}, {field}')
            row[field] = one[field]
        for metric in GATE_METRICS:
            preparation = (5 * float(one[metric]) - float(five[metric])) / 4
            layer = (float(five[metric]) - float(one[metric])) / 4
            if preparation < -1e-7 or layer < -1e-7:
                raise ValueError(f'Negative affine component: {key}, {metric}')
            # Existing published tables store integer gate counts. Refuse silent
            # rounding if a future estimator/model no longer has this property.
            if not np.isclose(preparation, round(preparation), atol=1e-7, rtol=0):
                raise ValueError(f'Noninteger preparation estimate: {key}, {metric}')
            for depth, item in by_depth.iterrows():
                if not np.isclose(preparation + depth * layer, item[metric], atol=1e-7, rtol=0):
                    raise ValueError(f'Non-affine circuit estimates: {key}, {metric}')
            row[metric] = int(round(max(0, preparation)))
        rows.append(row)
    return pd.DataFrame(rows)


def matched_preparations(frame, methods):
    """Use exactly the same COPs across available methods within each gate set."""
    if frame.empty: return frame.copy()
    chunks = []
    for _, group in frame.groupby('gate_set', sort=False):
        present = [m for m in methods if m in set(group.method)]
        if not present: continue
        common = set.intersection(*(set(group.loc[group.method == m, 'instance_id']) for m in present))
        chunks.append(group[group.method.isin(present) & group.instance_id.isin(common)])
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def export_summaries(frame, directory):
    """Export total-gate preparation summaries for manuscript tables."""
    from pathlib import Path
    from scipy.stats import t
    directory = Path(directory)
    paths = []
    for suffix, groups in [('overall', ['method']), ('by_size', ['method','n_x']),
                           ('by_overlap', ['method','regime']),
                           ('by_size_and_overlap', ['method','n_x','regime'])]:
        summary = frame.groupby(groups, sort=False).agg(
            COPs=('instance_id','nunique'), mean_total_gates=('total_gates','mean'),
            sd_total_gates=('total_gates','std'),
            mean_register_qubits=('logical_qubits','mean')).reset_index()
        summary['ci95_half_width'] = (t.ppf(.975,summary.COPs-1) *
                                     summary.sd_total_gates / np.sqrt(summary.COPs))
        summary['ci95_lower'] = summary.mean_total_gates-summary.ci95_half_width
        summary['ci95_upper'] = summary.mean_total_gates+summary.ci95_half_width
        path=directory/f'initial_preparation_summary_{suffix}.csv'
        summary.to_csv(path,index=False);paths.append(path)
    return paths
