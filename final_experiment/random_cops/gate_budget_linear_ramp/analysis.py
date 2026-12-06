"""Read fixed-ramp results and compare them with the existing gate-budget runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from tuning.storage import digest
from ..gate_budget.budgets import LABELS
from .schedule import ANGLE_SCHEME, MIXER_CONVENTION


def load_results(output, budgets, references):
    """Only completed, full-profile, true-target ramp results enter comparisons."""
    output = Path(output)
    rows, completion = [], []
    manifest_hash = digest(list(references.values()))
    common_settings = None
    expected_budgets = {(row["method"], row["instance_id"]): row
                        for row in budgets.to_dict("records")}
    for key, label in LABELS.items():
        seen, statuses = set(), []
        directories = [output / key, *sorted(output.glob(key + "_shard_*"))]
        for directory in directories:
            path = directory / "run.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            config = run["config"]
            if config.get("profile") != "full":
                continue
            if (run["manifest_hash"] != manifest_hash or config.get("method") != key or
                    config.get("angle_scheme") != ANGLE_SCHEME or
                    config.get("mixer_convention") != MIXER_CONVENTION or config.get("compiled") is not False):
                raise ValueError(f"Not a matching uncompiled linear-ramp run: {directory}")
            settings = {name: config[name] for name in (
                "delta_gamma", "delta_beta", "shots", "sampling_seed",
                "cost_normalization", "mixer_convention")}
            if common_settings is not None and settings != common_settings:
                raise ValueError("Linear-ramp settings differ across methods or shards")
            common_settings = settings
            for path in directory.glob("final_*/status.json"):
                statuses.append(json.loads(path.read_text()).get("status"))
            for path in sorted(directory.glob("final_*/result.json")):
                row = json.loads(path.read_text())
                iid = path.parent.name
                if iid in seen:
                    raise ValueError(f"Duplicate linear-ramp result: {key}, {iid}")
                expected = expected_budgets[(key, iid)]
                for field in ("target_depth", "reference_depth", "gate_budget", "actual_gates", "minimum_depth_overrun"):
                    if row[field] != expected[field]:
                        raise ValueError(f"Linear-ramp budget mismatch: {path}, {field}")
                if row["identity"] != digest([run["identifier"], iid, expected]):
                    raise ValueError(f"Linear-ramp result identity mismatch: {path}")
                if (row.get("method") != key or row.get("instance_id") != iid or
                        row.get("depth") != expected["target_depth"] or
                        row.get("angle_scheme") != ANGLE_SCHEME or row.get("mixer_convention") != MIXER_CONVENTION or
                        row.get("compiled") is not False or
                        row.get("compile_seconds") != 0 or row.get("optimize_seconds") != 0 or
                        any(row.get(name) != config[name] for name in ("delta_gamma", "delta_beta", "shots"))):
                    raise ValueError(f"Invalid linear-ramp result: {path}")
                rows.append({**row, "method": label, "source": str(path),
                             "overlap_level": references[iid]["o"],
                             "n_x": references[iid]["n_x"]})
                seen.add(iid)
        expected = int((budgets.method == key).sum())
        completion.append({"Method": label, "Expected": expected, "Completed": len(seen),
                           "Running": statuses.count("running"), "Failed": statuses.count("failed"),
                           "Interrupted": statuses.count("interrupted"), "Remaining": expected - len(seen)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["instance_id", "method", "reference_depth", "minimum_depth_overrun"])
    return frame, pd.DataFrame(completion)


def combined_results(optimized, ramp, include_overruns=True):
    """All displayed curves use common COPs; no imputation or optimized fallback."""
    if ramp.empty:
        return pd.DataFrame()
    old = optimized[optimized.reference_depth == 1].copy()
    new = ramp[ramp.reference_depth == 1].copy()
    if not include_overruns:
        for frame in (old, new):
            invalid = frame.minimum_depth_overrun.fillna(False).astype(bool)
            frame.drop(frame[invalid].index, inplace=True)
    old["condition"] = "Optimized"
    old["computation_seconds"] = old.uncompiled_total_optimization_seconds
    new["condition"] = "Mixer-Scaled Ramp"
    combined = pd.concat([old, new], ignore_index=True)
    groups = [set(group.instance_id) for _, group in combined.groupby(["method", "condition"])]
    ids = set.intersection(*groups)
    return combined[combined.instance_id.isin(ids)].copy()


def paired_summary(combined):
    rows = []
    for method in LABELS.values():
        ramp = combined[(combined.method == method) & (combined.condition == "Mixer-Scaled Ramp")]
        if ramp.empty:
            continue
        for other, condition in [(method, "Optimized"), ("QAOA+", "Optimized")]:
            baseline = combined[(combined.method == other) & (combined.condition == condition)]
            pair = ramp.merge(baseline, on="instance_id", suffixes=("_ramp", "_reference"), validate="one_to_one")
            for metric in ("p_optimal", "p_feasible", "ar_feas"):
                difference = (pair[metric + "_ramp"] - pair[metric + "_reference"]).dropna()
                n = len(difference)
                rows.append(dict(Method=method, Reference=other, Metric=metric, COPs=n,
                    Mean_Difference=difference.mean(), CI95_Half_Width=(
                        t.ppf(.975, n - 1) * difference.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan),
                    Ramp_Wins=int((difference > 1e-12).sum()),
                    Ties=int((difference.abs() <= 1e-12).sum()),
                    Ramp_Losses=int((difference < -1e-12).sum())))
    return pd.DataFrame(rows)


def plot_results(combined, ramp, writer, colors, markers):
    """Standalone figures in the notebook's existing colors and typography."""
    import matplotlib.pyplot as plt
    from ..gate_budget.plot_style import plot_interval, method_label, condition_style
    from matplotlib.lines import Line2D
    if combined.empty:
        return
    metrics = [("p_optimal", r"$P(\mathrm{opt})$"), ("p_feasible", r"$P(\mathrm{feas})$"),
               ("ar_feas", r"$\mathrm{AR}_{\mathrm{feas}}$")]
    order = ["QAOA+", "PC-QAOA (StatePrep)", "PC-QAOA"]
    styles = {"Optimized": "-", "Mixer-Scaled Ramp": "-"}

    def legend(ax):
        handles=[]
        pairs=combined[['method','condition']].drop_duplicates().itertuples(index=False,name=None)
        for method,condition in pairs:
            color,marker=condition_style(method,condition)
            handles.append(Line2D([],[],color=color,marker=marker,
                                  label=method_label(method,condition),linewidth=1.4))
        ax.legend(handles=handles,frameon=False,fontsize=9,ncol=3)

    def curves(frame, metric, ylabel, filename, extra=""):
        fig, ax = plt.subplots(figsize=(6.8, 4.0))
        for (method, condition), group in frame.groupby(["method", "condition"], sort=False):
            stats = group.groupby("n_x")[metric].agg(["mean", "std", "count"])
            half = t.ppf(.975, stats["count"] - 1) * stats["std"] / np.sqrt(stats["count"])
            color,marker=condition_style(method,condition)
            plot_interval(ax,stats.index, stats["mean"], yerr=np.nan_to_num(half),
                        color=color, marker=marker, linestyle=styles[condition],
                        linewidth=2., capsize=3, alpha=.8)
        ax.set(xlabel=r"Problem Size ($n$)", ylabel=ylabel,
               title=ylabel + r" vs. Problem Size ($n$)" + extra)
        ax.set_xticks(sorted(frame.n_x.unique()))
        legend(ax)
        writer.save(fig, filename)

    for metric, ylabel in metrics:
        curves(combined, metric, ylabel, "linear_ramp_mixer_scaled_" + metric + "_by_size")
    for overlap, group in combined.groupby("overlap_level"):
        curves(group, "p_optimal", r"$P(\mathrm{opt})$", f"linear_ramp_mixer_scaled_p_optimal_overlap_{int(overlap)}",
               f": Overlap {int(overlap)}")
    for method, slug in [("PC-QAOA", "vcg"), ("PC-QAOA (StatePrep)", "stateprep")]:
        left = combined[(combined.method == method) & (combined.condition == "Mixer-Scaled Ramp")]
        if left.empty:
            continue
        for other, reference_slug in [(method, "optimized"), ("QAOA+", "qaoa_plus")]:
            right = combined[(combined.method == other) & (combined.condition == "Optimized")]
            pair = left.merge(right, on="instance_id", suffixes=("_ramp", "_reference"), validate="one_to_one")
            for metric, label in metrics:
                fig, ax = plt.subplots(figsize=(5.9, 4.7))
                ax.scatter(pair[metric + "_reference"], pair[metric + "_ramp"],
                           color=condition_style(method,"Mixer-Scaled Ramp")[0], marker=condition_style(method,"Mixer-Scaled Ramp")[1], s=22, alpha=.62)
                ax.plot([0, 1], [0, 1], "--", color="#4D4D4D", linewidth=1.2)
                ax.set(xlabel=method_label(other) + " " + label,
                       ylabel=method_label(method,"Mixer-Scaled Ramp") + " " + label,
                       title="Linear-Ramp " + label + " vs. Optimized " + label,
                       xlim=(-.02, 1.02), ylim=(-.02, 1.02))
                writer.save(fig, f"linear_ramp_mixer_scaled_{slug}_{metric}_vs_{reference_slug}")
    groups = list(combined.groupby(["method", "condition"], sort=False))
    offsets = np.linspace(-.30, .30, len(groups))
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for ((method, condition), group), offset in zip(groups, offsets):
        group = group[group.computation_seconds > 0].sort_values("instance_id")
        jitter = np.random.default_rng(20261110).uniform(-.035, .035, len(group))
        ax.scatter(group.n_x + offset + jitter, group.computation_seconds, color=condition_style(method,condition)[0],
                   marker=condition_style(method,condition)[1], s=18, alpha=.62)
    legend(ax)
    ax.set(xlabel=r"Problem Size ($n$)", ylabel="Computation Time (s)",
           title=r"Computation Time vs. Problem Size ($n$)", yscale="log")
    ax.set_xticks(sorted(combined.n_x.unique()))
    writer.save(fig, "linear_ramp_mixer_scaled_computation_time_by_size")
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for index, (method, group) in enumerate(ramp.groupby("method", sort=False)):
        ax.scatter(group.n_x + (-.13 if index == 0 else .13), group.total_seconds,
                   color=condition_style(method,"Mixer-Scaled Ramp")[0], marker=condition_style(method,"Mixer-Scaled Ramp")[1], s=18, alpha=.62, label=method_label(method,"Mixer-Scaled Ramp"))
    ax.set(xlabel=r"Problem Size ($n$)", ylabel="Run Time (s)",
           title=r"Mixer-Scaled Ramp Run Time vs. Problem Size ($n$)", yscale="log")
    ax.set_xticks(sorted(ramp.n_x.unique()))
    ax.legend(frameon=False)
    writer.save(fig, "linear_ramp_mixer_scaled_total_run_time_by_size")
