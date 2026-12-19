"""Figures, tables, and statistics from saved benchmark results."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import t

# ---------------------------------------------------------------------------
# Plot settings
# ---------------------------------------------------------------------------
COLORS = {
    "PC-QAOA": "#1f77b4",
    "QAOA+": "#ff7f0e",
    "GM-QAOA": "#2ca02c",
    "PenaltyQAOA": "#d62728",
}
LEGEND_ORDER = ["PC-QAOA", "QAOA+", "GM-QAOA", "PenaltyQAOA"]
VARIANT_COLORS = {
    "Gate budget": "#9467bd",
    "Linear ramp": "#8c564b",
}
EXCEPTION_COLOR = "#777777"
METRICS = [
    ("ar_feas", r"$\mathrm{AR}_{\mathrm{feas}}$"),
    ("p_feasible", r"$P(\mathrm{feas})$"),
    ("p_optimal", r"$P(\mathrm{opt})$"),
]


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing ``experiments/config.json``."""
    base = Path(start).resolve() if start is not None else Path(__file__).resolve()
    candidates = [base, *base.parents]
    for path in candidates:
        if (path / "experiments/config.json").exists():
            return path
    raise FileNotFoundError(
        "Could not locate repository root containing experiments/config.json"
    )


def apply_paper_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "lines.linewidth": 1.4,
        "lines.markersize": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def mean_ci_halfwidth(values: pd.Series | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return mean, 0.0
    std = float(np.std(arr, ddof=1))
    hw = float(t.ppf(0.975, n - 1) * std / np.sqrt(n))
    return mean, hw


def format_mean_ci(values: pd.Series | np.ndarray, decimals: int = 4) -> str:
    mean, hw = mean_ci_halfwidth(values)
    return f"{mean:.{decimals}f} ± {hw:.{decimals}f}"


def _curve(ax, frame: pd.DataFrame, group: str, metric: str, color: str,
           marker: str = "o", ls: str = "-") -> None:
    stats = frame.groupby(group)[metric].agg(["mean", "std", "count"])
    ci = t.ppf(0.975, stats["count"] - 1) * stats["std"] / np.sqrt(stats["count"])
    ax.fill_between(
        stats.index, stats["mean"] - ci, stats["mean"] + ci,
        color=color, alpha=0.16, linewidth=0, zorder=1,
    )
    ax.plot(stats.index, stats["mean"], color=color, marker=marker, ls=ls, zorder=3)


def _add_mean_layer_axis(ax, allocations: pd.DataFrame,
                         size: str = "n_x", layers: str = "target_depth"):
    assert len(allocations) == 500 and allocations["instance_id"].is_unique
    means = allocations.groupby(size)[layers].mean().reindex(range(4, 11))
    assert means.notna().all()
    top = ax.secondary_xaxis("top")
    top.set_xticks(means.index)
    top.set_xticklabels([f"{value:.1f}" for value in means])
    top.set_xlabel("Mean PC-QAOA Layers", fontsize=8, labelpad=5)
    top.tick_params(axis="x", labelsize=6, pad=2)
    top.spines["top"].set_visible(False)
    return means


@dataclass
class PaperData:
    repo_root: Path
    manifest: dict
    meta: pd.DataFrame
    equal_layer: pd.DataFrame
    resources: pd.DataFrame
    prep: pd.DataFrame
    q_obs: pd.DataFrame
    q_alloc: pd.DataFrame
    gm_obs: pd.DataFrame
    gm_alloc: pd.DataFrame
    test_ids: set[str]


def load_paper_data(repo_root: Path | None = None) -> PaperData:
    """Load and validate all 500-COP results directly from committed raw files."""
    repo = find_repo_root(repo_root)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from experiments.preparation_analysis import initial_preparation_rows
    from experiments.gate_budget.budgets import budget_table

    here = repo / "experiments"
    results = here / "results"

    # 1. Manifest & instance metadata (500 COPs, 50 primary-constraint clusters)
    manifest = json.loads((here / "artifacts/manifest.json").read_text(encoding="utf-8"))
    meta_rows = []
    for r in manifest["instances"]:
        meta_rows.append({
            "instance_id": r["id"],
            "vcg_id": r["vcg_id"],
            "vcg_family": r["vcg_family"],
            "n": int(r["n_x"]),
            "m": int(r["m"]),
            "overlap": int(r["o"]),
            "regime": r["regime"],
            "n_structural": int(r["n_structural"]),
            "n_penalty": int(r["n_penalty"]),
            "feasible_count": int(r["feasible_count"]),
            "structural_feasible_count": int(r["structural_feasible_count"]),
            "feasible_fraction": float(r["feasible_fraction"]),
            "structural_feasible_fraction": float(r["structural_feasible_fraction"]),
        })
    meta = pd.DataFrame(meta_rows)
    ids = set(meta["instance_id"])
    assert len(ids) == 500

    # 2. Equal-layer observations (4 methods x 5 depths x 500 COPs = 10,000 rows)
    method_map = {
        "pcqaoa_stateprep": "PC-QAOA",
        "qaoa_plus": "QAOA+",
        "gm_qaoa": "GM-QAOA",
        "penaltyqaoa": "PenaltyQAOA",
    }
    frames = []
    for key, label in method_map.items():
        raw = pd.read_csv(results / "equal_layer" / key / "depths.csv")
        assert len(raw) == 2500 and set(raw["depth"]) == {1, 2, 3, 4, 5}
        assert raw["shots"].eq(10000).all()
        f = raw[["instance_id", "depth", "conditional_quality", "p_feasible", "p_optimal", "optimize_seconds"]].copy()
        f.rename(columns={"conditional_quality": "ar_feas"}, inplace=True)
        f["ar_feas"] = f["ar_feas"].fillna(0.0)
        f["method"] = label
        frames.append(f.merge(meta, on="instance_id", validate="many_to_one"))
    equal_layer = pd.concat(frames, ignore_index=True)

    # 3. Logical circuit resources & analytically recovered initial preparation
    res_raw = pd.concat([
        pd.read_csv(results / "resource_estimates/final_circuit_resources.csv"),
        pd.read_csv(results / "stateprep_resource_estimates/stateprep_circuit_resources.csv"),
        pd.read_csv(results / "gm_resource_estimates/gm_circuit_resources.csv"),
    ], ignore_index=True)
    resources = res_raw.loc[
        res_raw["gate_set"].eq("nisq")
        & res_raw["depth"].isin([1, 5])
        & res_raw["method"].isin(["PC-QAOA (StatePrep)", "QAOA+", "GM-QAOA", "PenaltyQAOA"])
    ].copy()
    resources["method"] = resources["method"].replace({"PC-QAOA (StatePrep)": "PC-QAOA"})
    assert resources.groupby(["method", "depth"]).size().eq(500).all()
    prep = initial_preparation_rows(resources)
    assert prep.groupby("method").size().eq(500).all()

    compiled = pd.read_csv(results / "circuit_resources/logical.csv")
    resources = compiled.loc[compiled["p"].isin([1, 5])].rename(columns={
        "depth": "circuit_depth", "p": "depth", "cnot": "two_qubit_gates", "qubits": "logical_qubits",
    }).copy()
    assert resources.groupby(["method", "depth"]).size().eq(500).all()

    # 4. One-layer QAOA+ gate-budget comparison (V-GB, LR-GB, QAOA+ p=1)
    q_budget = pd.read_csv(results / "gate_budget/pcqaoa_stateprep_qaoa_p1/comparisons.csv")
    assert len(q_budget) == 500 and set(q_budget["instance_id"]) == ids
    q_ramp = pd.read_csv(results / "linear_ramp_qaoa_p1/pcqaoa_stateprep/results.csv")
    assert len(q_ramp) == 500 and set(q_ramp["instance_id"]) == ids
    q_ref = equal_layer.loc[equal_layer["method"].eq("QAOA+") & equal_layer["depth"].eq(1)].copy()
    q_alloc = q_budget[["instance_id", "n_x", "target_depth", "minimum_depth_overrun"]].copy()

    metric_cols = ["instance_id", "ar_feas", "p_feasible", "p_optimal"]
    q_vgb = q_budget[metric_cols].merge(meta, on="instance_id", validate="one_to_one").assign(condition=r"PC-QAOA$^{\mathrm{V-GB}}$")
    q_lrgb = q_ramp[metric_cols].merge(meta, on="instance_id", validate="one_to_one").assign(condition=r"PC-QAOA$^{\mathrm{LR-GB}}$")
    q_ref_df = q_ref[metric_cols].merge(meta, on="instance_id", validate="one_to_one").assign(condition="QAOA+, $p=1$")
    q_obs = pd.concat([q_vgb, q_lrgb, q_ref_df], ignore_index=True)

    # 5. Five-layer GM-QAOA gate-budget comparison (V-GB, LR-GB, GM-QAOA p=5)
    gm_btable = budget_table(reference_depths=(5,), reference_method="GM-QAOA")
    gm_btable = gm_btable.loc[gm_btable["method"].eq("pcqaoa_stateprep")].copy()
    gm_alloc = gm_btable[["instance_id", "n_x", "target_depth", "overrun_gates"]].copy()
    gm_alloc["within_budget"] = gm_alloc["overrun_gates"].eq(0)
    assert len(gm_alloc) == 500 and gm_alloc["within_budget"].all()

    gm_var = pd.read_csv(results / "gate_budget/pcqaoa_stateprep_gm_qaoa_p5/comparisons.csv")
    gm_ramp = pd.read_csv(results / "linear_ramp_gm_p5/pcqaoa_stateprep/results.csv")
    gm_ref = equal_layer.loc[equal_layer["method"].eq("GM-QAOA") & equal_layer["depth"].eq(5)].copy()
    assert len(gm_var) == 500 and len(gm_ramp) == 500 and len(gm_ref) == 500

    gm_vgb = gm_var[metric_cols].merge(meta, on="instance_id", validate="one_to_one").assign(method="V-GB")
    gm_lrgb = gm_ramp[metric_cols].merge(meta, on="instance_id", validate="one_to_one").assign(method="LR-GB")
    gm_ref_df = gm_ref[metric_cols].merge(meta, on="instance_id", validate="one_to_one").assign(method="GM-QAOA")
    gm_obs = pd.concat([gm_vgb, gm_lrgb, gm_ref_df], ignore_index=True)

    # 6. Calibration split (100 held-out test COPs from 10 primary-constraint clusters)
    split = json.loads((here / "linear_ramp/calibration_split.json").read_text(encoding="utf-8"))
    test_vcgs = {k for k, v in split["groups"].items() if v == "test"}
    test_ids = set(meta.loc[meta["vcg_id"].isin(test_vcgs), "instance_id"])
    assert len(test_ids) == 100

    return PaperData(
        repo_root=repo,
        manifest=manifest,
        meta=meta,
        equal_layer=equal_layer,
        resources=resources,
        prep=prep,
        q_obs=q_obs,
        q_alloc=q_alloc,
        gm_obs=gm_obs,
        gm_alloc=gm_alloc,
        test_ids=test_ids,
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _legend_handles():
    handles = [Line2D([], [], color=COLORS[name], label=name) for name in LEGEND_ORDER]
    handles += [
        Line2D([], [], color="#555555", marker=m, ls=ls, label=f"$p={d}$")
        for d, m, ls in [(1, "^", "--"), (5, "o", "-")]
    ]
    return handles


def figure_2_solution_comparison(data: PaperData, save_dir: Path | None = None):
    """Manuscript Figure 2: Equal-layer solution quality (3x2)."""
    apply_paper_rcparams()
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 3.38), sharex="col")
    for row, (metric, label) in enumerate(METRICS):
        for col, group in enumerate(["depth", "n"]):
            ax = axes[row, col]
            for method in LEGEND_ORDER:
                frame = data.equal_layer.loc[data.equal_layer["method"].eq(method)]
                if group == "depth":
                    _curve(ax, frame, group, metric, COLORS[method])
                else:
                    for depth in [1, 5]:
                        _curve(
                            ax,
                            frame.loc[frame["depth"].eq(depth)],
                            group,
                            metric,
                            COLORS[method],
                            marker="^" if depth == 1 else "o",
                            ls="--" if depth == 1 else "-",
                        )
            ax.set_ylabel(label)
            ax.set_xticks(range(1, 6) if col == 0 else range(4, 11))
            if row == 2:
                ax.set_xlabel(r"Optimization Layers ($p$)" if col == 0 else r"Decision Variables ($n$)")
            else:
                ax.tick_params(labelbottom=False)
    fig.legend(
        handles=_legend_handles(), loc="upper center", bbox_to_anchor=(0.52, 1.02),
        ncol=6, frameon=False, columnspacing=1.1, handletextpad=0.5, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.085, right=0.99, bottom=0.105, top=0.925, wspace=0.26, hspace=0.15)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(save_dir / f"main_solution_comparison.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    return fig


def figure_3_resources(data: PaperData, save_dir: Path | None = None):
    """Manuscript Figure 3: Initial preparation and full-circuit logical gate resources (1x3)."""
    apply_paper_rcparams()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.72))
    for method in LEGEND_ORDER:
        p_frame = data.prep.loc[data.prep["method"].eq(method)]
        _curve(axes[0], p_frame, "n_x", "total_gates", COLORS[method])
        _curve(axes[1], p_frame, "n_x", "two_qubit_gates", COLORS[method])
        for depth in [1, 5]:
            r_frame = data.resources.loc[data.resources["method"].eq(method) & data.resources["depth"].eq(depth)]
            _curve(
                axes[2], r_frame, "n_x", "total_gates", COLORS[method],
                marker="^" if depth == 1 else "o", ls="--" if depth == 1 else "-",
            )
    for ax, label in zip(axes, ["Initial Total Gates", "Initial CNOT Gates", "Total Gates"]):
        ax.set(xlabel=r"Decision Variables ($n$)", ylabel=label)
        ax.set_xticks(range(4, 11))
        ax.tick_params(labelsize=7)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    fig.legend(
        handles=_legend_handles(), loc="upper center", bbox_to_anchor=(0.52, 1.02),
        ncol=6, frameon=False, columnspacing=1.1, handletextpad=0.5, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.23, top=0.80, wspace=0.48)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(save_dir / f"resources_compact.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    return fig


def figure_4_gate_budget(data: PaperData, save_dir: Path | None = None):
    """Manuscript Figure 4: Gate-budget comparisons under 1-layer QAOA+ and 5-layer GM-QAOA (2x3)."""
    apply_paper_rcparams()
    q_styles = [
        (r"PC-QAOA$^{\mathrm{V-GB}}$", VARIANT_COLORS["Gate budget"], "s"),
        (r"PC-QAOA$^{\mathrm{LR-GB}}$", VARIANT_COLORS["Linear ramp"], "^"),
        ("QAOA+, $p=1$", COLORS["QAOA+"], "D"),
    ]
    gm_styles = [
        ("V-GB", VARIANT_COLORS["Gate budget"], "s"),
        ("LR-GB", VARIANT_COLORS["Linear ramp"], "^"),
        ("GM-QAOA", COLORS["GM-QAOA"], "D"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.05))
    for col, (metric, ylabel) in enumerate(METRICS):
        ax0 = axes[0, col]
        for cond, color, marker in q_styles:
            _curve(ax0, data.q_obs.loc[data.q_obs["condition"].eq(cond)], "n", metric, color, marker=marker)
        ax0.set(ylabel=ylabel, xlim=(3.6, 10.4))
        ax0.set_xticks(range(4, 11))
        ax0.tick_params(labelsize=7, labelbottom=False)

        ax1 = axes[1, col]
        for method, color, marker in gm_styles:
            _curve(ax1, data.gm_obs.loc[data.gm_obs["method"].eq(method)], "n", metric, color, marker=marker)
        ax1.set(xlabel=r"Decision Variables ($n$)", ylabel=ylabel, xlim=(3.6, 10.4))
        ax1.set_xticks(range(4, 11))
        ax1.tick_params(labelsize=7)
        if metric == "p_optimal":
            for ax in (ax0, ax1):
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, -0.05), max(hi, 1.05))
                ax.set_yticks([0.0, 0.5, 1.0])

    _add_mean_layer_axis(axes[0, 0], data.q_alloc)
    _add_mean_layer_axis(axes[1, 0], data.gm_alloc)
    axes[0, 1].set_title("(a) One-layer QAOA+ gate budget", fontsize=8.5, pad=10, loc="left", x=0.18)
    axes[1, 1].set_title("(b) Five-layer GM-QAOA gate budget", fontsize=8.5, pad=10, loc="left", x=0.15)
    gb_handles = [
        Line2D([], [], color=VARIANT_COLORS["Gate budget"], marker="s", label=r"PC-QAOA$^{\mathrm{V\text{-}GB}}$", lw=1.3, markersize=3.5),
        Line2D([], [], color=VARIANT_COLORS["Linear ramp"], marker="^", label=r"PC-QAOA$^{\mathrm{LR\text{-}GB}}$", lw=1.3, markersize=3.5),
        Line2D([], [], color=COLORS["QAOA+"], marker="D", label="QAOA+, $p=1$", lw=1.3, markersize=3.5),
        Line2D([], [], color=COLORS["GM-QAOA"], marker="D", label="GM-QAOA, $p=5$", lw=1.3, markersize=3.5),
    ]
    fig.legend(
        handles=gb_handles, loc="upper center", bbox_to_anchor=(0.52, 1.02),
        ncol=4, frameon=False, fontsize=7.5, columnspacing=1.4, handletextpad=0.5, handlelength=1.8,
    )
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.115, top=0.82, wspace=0.38, hspace=0.62)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(save_dir / f"gate_budget_compact.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    return fig


def figure_6_budget_depths(data: PaperData, save_dir: Path | None = None):
    """Appendix Figure 6: Gate-budget layer-allocation histograms (1x2)."""
    apply_paper_rcparams()
    q_edges = [0.5, 5.5, 10.5, 25.5, 50.5, 100.5, 250.5, 500.5]
    q_tot, _ = np.histogram(data.q_alloc["target_depth"], bins=q_edges)
    q_exc, _ = np.histogram(
        data.q_alloc.loc[data.q_alloc["minimum_depth_overrun"], "target_depth"], bins=q_edges
    )
    assert q_tot.sum() == 500 and q_exc.sum() == 133

    gm_edges = np.arange(0.5, 36, 5)
    gm_tot, _ = np.histogram(data.gm_alloc["target_depth"], bins=gm_edges)
    gm_exc, _ = np.histogram(
        data.gm_alloc.loc[~data.gm_alloc["within_budget"], "target_depth"], bins=gm_edges
    )
    assert gm_tot.sum() == 500 and gm_exc.sum() == 0

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(7.0, 1.65))
    x_l = np.arange(len(q_tot))
    ax_l.bar(x_l, q_exc, color=EXCEPTION_COLOR, hatch="////", edgecolor="white", lw=0.6)
    ax_l.bar(x_l, q_tot - q_exc, bottom=q_exc, color=EXCEPTION_COLOR)
    ax_l.text(
        0, 66.5, "133", color="white", ha="center", va="center", fontsize=7.5,
        bbox=dict(facecolor=EXCEPTION_COLOR, edgecolor="none", pad=1),
    )
    ax_l.text(0, 183, "100", color="white", ha="center", va="center", fontsize=7.5)
    for i, c in enumerate(q_tot[1:], 1):
        ax_l.text(i, c + 4, str(c), ha="center", fontsize=7.5)
    ax_l.set_xticks(x_l, ["1–5", "6–10", "11–25", "26–50", "51–100", "101–250", "251–500"], rotation=28, ha="right")
    ax_l.set(xlabel=r"Optimization Layers ($p$)", ylabel="COP Count", ylim=(0, 268))
    ax_l.set_title("(a) One-layer QAOA+ gate budget", fontsize=8.5, pad=6)

    x_r = np.arange(len(gm_tot))
    ax_r.bar(x_r, gm_tot, color=EXCEPTION_COLOR)
    for i, c in enumerate(gm_tot):
        if c:
            ax_r.text(i, c + 2.5, str(c), ha="center", fontsize=7.5)
    ax_r.set_xticks(x_r, [f"{i}–{i+4}" for i in range(1, 36, 5)], rotation=28, ha="right")
    ax_r.set(xlabel=r"Optimization Layers ($p$)", ylim=(0, float(max(gm_tot)) * 1.18))
    ax_r.set_title("(b) Five-layer GM-QAOA gate budget", fontsize=8.5, pad=6)

    hist_handles = [
        Patch(facecolor=EXCEPTION_COLOR, edgecolor="white", hatch="////", label="No affordable layer; kept at $p=1$"),
        Patch(facecolor=EXCEPTION_COLOR, label="Within budget"),
    ]
    fig.legend(
        handles=hist_handles, loc="upper center", bbox_to_anchor=(0.52, 1.04),
        ncol=2, frameon=False, fontsize=7.5,
    )
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.30, top=0.78, wspace=0.20)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(save_dir / f"budget_depths_compact.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    return fig


def render_all_figures(data: PaperData, save_dir: Path) -> list[Path]:
    """Render all four paper data figures (PDF + PNG) into ``save_dir``."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    for fn in (figure_2_solution_comparison, figure_3_resources, figure_4_gate_budget, figure_6_budget_depths):
        fig = fn(data, save_dir=save_dir)
        plt.close(fig)
    return sorted(save_dir.glob("*.pdf"))


# ---------------------------------------------------------------------------
# Tables and statistical summaries
# ---------------------------------------------------------------------------
def _summary_row(label: str, df: pd.DataFrame, group: str = "") -> dict:
    row = {"Group": group, "Method": label} if group else {"Method": label}
    for col, name in [("ar_feas", "AR_feas"), ("p_feasible", "P(feas)"), ("p_optimal", "P(opt)")]:
        row[name] = format_mean_ci(df[col], decimals=4)
    return row


def table_1_main_summary(data: PaperData) -> pd.DataFrame:
    """Manuscript Table 1: Equal-layer (p=5) and both gate-budget summaries across 500 COPs."""
    rows = []
    eq5 = data.equal_layer.loc[data.equal_layer["depth"].eq(5)]
    for m in LEGEND_ORDER:
        rows.append(_summary_row(m, eq5.loc[eq5["method"].eq(m)], group="Equal layers (p=5)"))
    for cond, label in [
        (r"PC-QAOA$^{\mathrm{V-GB}}$", "PC-QAOA^{V-GB}"),
        (r"PC-QAOA$^{\mathrm{LR-GB}}$", "PC-QAOA^{LR-GB}"),
        ("QAOA+, $p=1$", "QAOA+, p=1"),
    ]:
        rows.append(_summary_row(label, data.q_obs.loc[data.q_obs["condition"].eq(cond)], group="1-layer QAOA+ budget"))
    for key, label in [("V-GB", "PC-QAOA^{V-GB}"), ("LR-GB", "PC-QAOA^{LR-GB}"), ("GM-QAOA", "GM-QAOA, p=5")]:
        rows.append(_summary_row(label, data.gm_obs.loc[data.gm_obs["method"].eq(key)], group="5-layer GM-QAOA budget"))
    return pd.DataFrame(rows)


def tables_dataset_and_search_space(data: PaperData) -> dict[str, pd.DataFrame]:
    """Appendix C dataset counts (size, overlap, structural partition) & search-space reduction."""
    by_n = data.meta.groupby("n").size().rename("COPs").to_frame()
    by_overlap = (
        data.meta.groupby(["overlap", "n_structural", "n_penalty"])
        .size()
        .rename("COPs")
        .reset_index()
    )
    ss_rows = []
    for label, sub in [
        ("All 500 COPs", data.meta),
        ("Disjoint (o=0, 250)", data.meta.loc[data.meta["overlap"].eq(0)]),
        ("Overlap o=1 (125)", data.meta.loc[data.meta["overlap"].eq(1)]),
        ("Overlap o=2 (125)", data.meta.loc[data.meta["overlap"].eq(2)]),
    ]:
        ss_rows.append({
            "Group": label,
            "Median |F|": float(sub["feasible_count"].median()),
            "Mean |F|": float(sub["feasible_count"].mean()),
            "Median |F_str|": float(sub["structural_feasible_count"].median()),
            "Mean |F_str|": float(sub["structural_feasible_count"].mean()),
            "Mean |F|/2^n (%)": 100.0 * float(sub["feasible_fraction"].mean()),
            "Mean |F_str|/2^n (%)": 100.0 * float(sub["structural_feasible_fraction"].mean()),
            "Mean (1 - |F_str|/2^n) (%)": 100.0 * (1.0 - float(sub["structural_feasible_fraction"].mean())),
        })
    return {
        "by_size": by_n,
        "by_overlap_partition": by_overlap,
        "search_space": pd.DataFrame(ss_rows),
    }


def table_7_resources(data: PaperData) -> pd.DataFrame:
    """Circuit resources and cumulative optimization time."""
    rows = []
    for column, label in [("total_gates", "Initial Total Gates"),
                          ("one_qubit_gates", "Initial Single-Qubit Gates"),
                          ("two_qubit_gates", "Initial CNOT Gates")]:
        rows.append({"Resource": label, **{
            m: format_mean_ci(data.prep.loc[data.prep.method.eq(m), column], decimals=1)
            for m in LEGEND_ORDER}})
    for depth, column, label in [
        (1, "total_gates", "Total Gates (p=1)"), (5, "total_gates", "Total Gates (p=5)"),
        (5, "two_qubit_gates", "CNOT Gates (p=5)"), (5, "circuit_depth", "Depth (p=5)"),
        (5, "two_qubit_depth", "Two-Qubit Depth (p=5)"),
    ]:
        rows.append({"Resource": label, **{
            m: format_mean_ci(data.resources.loc[data.resources.method.eq(m) &
                              data.resources.depth.eq(depth), column], decimals=0)
            for m in LEGEND_ORDER}})
    routing = pd.read_csv(data.repo_root / "experiments/results/circuit_resources/routing.csv")
    for column, label in [("routed_cnot_5", "Routed CNOT"), ("routed_depth_5", "Routed Depth")]:
        for topology in ("line", "grid"):
            rows.append({"Resource": f"{label}, {topology.title()} (p=5)", **{
                m: format_mean_ci(routing.loc[routing.method.eq(m) & routing.topology.eq(topology), column], decimals=0)
                for m in LEGEND_ORDER}})
    qubits = data.resources.loc[data.resources.depth.eq(1)]
    rows.append({"Resource": "Mean Register Qubits", **{
        m: format_mean_ci(qubits.loc[qubits.method.eq(m), "logical_qubits"], decimals=3)
        for m in LEGEND_ORDER}})
    rows.append({"Resource": "Maximum Register Qubits", **{
        m: int(qubits.loc[qubits.method.eq(m), "logical_qubits"].max()) for m in LEGEND_ORDER}})
    times = data.equal_layer.groupby(["method", "instance_id"])["optimize_seconds"].sum().reset_index()
    rows.append({"Resource": "Optimization Time p=1..5 (s)", **{
        m: format_mean_ci(times.loc[times.method.eq(m), "optimize_seconds"], decimals=3)
        for m in LEGEND_ORDER}})
    return pd.DataFrame(rows)


def table_8_overlap_equal_layer(data: PaperData) -> pd.DataFrame:
    """Appendix Table 8: Equal-layer p=5 solution quality grouped by overlap."""
    eq5 = data.equal_layer.loc[data.equal_layer["depth"].eq(5)]
    rows = []
    groups = [
        ("All COPs (500)", eq5),
        ("Disjoint (250)", eq5.loc[eq5["overlap"].eq(0)]),
        ("Overlap o=1 (125)", eq5.loc[eq5["overlap"].eq(1)]),
        ("Overlap o=2 (125)", eq5.loc[eq5["overlap"].eq(2)]),
    ]
    for gname, sub in groups:
        for m in LEGEND_ORDER:
            rows.append(_summary_row(m, sub.loc[sub["method"].eq(m)], group=gname))
    return pd.DataFrame(rows)


def table_9_qaoa_budget_compliance(data: PaperData) -> pd.DataFrame:
    """Appendix Table 9: One-layer QAOA+ gate-budget results split by compliance (367 vs. 133)."""
    overrun_ids = set(data.q_alloc.loc[data.q_alloc["minimum_depth_overrun"], "instance_id"])
    rows = []
    for gname, mask in [
        ("Within budget (367)", ~data.q_obs["instance_id"].isin(overrun_ids)),
        ("Over-budget exceptions (133)", data.q_obs["instance_id"].isin(overrun_ids)),
    ]:
        sub = data.q_obs.loc[mask]
        for cond, label in [
            (r"PC-QAOA$^{\mathrm{V-GB}}$", "PC-QAOA^{V-GB}"),
            (r"PC-QAOA$^{\mathrm{LR-GB}}$", "PC-QAOA^{LR-GB}"),
            ("QAOA+, $p=1$", "QAOA+, p=1"),
        ]:
            rows.append(_summary_row(label, sub.loc[sub["condition"].eq(cond)], group=gname))
    return pd.DataFrame(rows)


def table_10_gate_budget_overlap(data: PaperData) -> pd.DataFrame:
    """Appendix Table 10: Both gate-budget studies grouped by overlap."""
    rows = []
    q_map = [
        (r"PC-QAOA$^{\mathrm{V-GB}}$", "V-GB", "PC-QAOA^{V-GB}"),
        (r"PC-QAOA$^{\mathrm{LR-GB}}$", "LR-GB", "PC-QAOA^{LR-GB}"),
        ("QAOA+, $p=1$", "GM-QAOA", "Reference"),
    ]
    groups = [
        ("All COPs (500)", None),
        ("Disjoint (250)", 0),
        ("Overlap o=1 (125)", 1),
        ("Overlap o=2 (125)", 2),
    ]
    for gname, ov in groups:
        q_sub = data.q_obs if ov is None else data.q_obs.loc[data.q_obs["overlap"].eq(ov)]
        gm_sub = data.gm_obs if ov is None else data.gm_obs.loc[data.gm_obs["overlap"].eq(ov)]
        for q_key, gm_key, label in q_map:
            qf = q_sub.loc[q_sub["condition"].eq(q_key)]
            gf = gm_sub.loc[gm_sub["method"].eq(gm_key)]
            rows.append({
                "Group": gname,
                "Method": label,
                "QAOA+ AR_feas": format_mean_ci(qf["ar_feas"]),
                "QAOA+ P(feas)": format_mean_ci(qf["p_feasible"]),
                "QAOA+ P(opt)": format_mean_ci(qf["p_optimal"]),
                "GM AR_feas": format_mean_ci(gf["ar_feas"]),
                "GM P(feas)": format_mean_ci(gf["p_feasible"]),
                "GM P(opt)": format_mean_ci(gf["p_optimal"]),
            })
    return pd.DataFrame(rows)


def held_out_test_summary(data: PaperData) -> pd.DataFrame:
    """Appendix E: Strictly out-of-sample 100-COP held-out test split (10,000 shots)."""
    rows = []
    q_test = data.q_obs.loc[data.q_obs["instance_id"].isin(data.test_ids)]
    for cond, label in [
        (r"PC-QAOA$^{\mathrm{LR-GB}}$", "PC-QAOA^{LR-GB}"),
        (r"PC-QAOA$^{\mathrm{V-GB}}$", "PC-QAOA^{V-GB}"),
        ("QAOA+, $p=1$", "QAOA+, p=1"),
    ]:
        rows.append(_summary_row(label, q_test.loc[q_test["condition"].eq(cond)], group="1-layer QAOA+ budget (100 test COPs)"))
    gm_test = data.gm_obs.loc[data.gm_obs["instance_id"].isin(data.test_ids)]
    for key, label in [("LR-GB", "PC-QAOA^{LR-GB}"), ("V-GB", "PC-QAOA^{V-GB}"), ("GM-QAOA", "GM-QAOA, p=5")]:
        rows.append(_summary_row(label, gm_test.loc[gm_test["method"].eq(key)], group="5-layer GM-QAOA budget (100 test COPs)"))
    return pd.DataFrame(rows)


def paired_clustered_ci_summary(data: PaperData) -> pd.DataFrame:
    """Appendix F: 50-primary-constraint clustered paired-difference 95% Student-t CIs."""
    def _clustered_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, metric: str) -> tuple[float, float, float, float]:
        merged = (
            df_a[["instance_id", "vcg_id", metric]]
            .merge(df_b[["instance_id", metric]], on="instance_id", suffixes=("_a", "_b"))
        )
        assert len(merged) == 500
        merged["diff"] = merged[f"{metric}_a"] - merged[f"{metric}_b"]
        cluster_means = merged.groupby("vcg_id")["diff"].mean()
        assert len(cluster_means) == 50
        mean, hw = mean_ci_halfwidth(cluster_means)
        return mean, hw, mean - hw, mean + hw

    eq5 = data.equal_layer.loc[data.equal_layer["depth"].eq(5)]
    comparisons = [
        ("PC-QAOA vs. PenaltyQAOA (p=5)", eq5.loc[eq5["method"].eq("PC-QAOA")], eq5.loc[eq5["method"].eq("PenaltyQAOA")], "p_optimal"),
        ("PC-QAOA vs. PenaltyQAOA (p=5)", eq5.loc[eq5["method"].eq("PC-QAOA")], eq5.loc[eq5["method"].eq("PenaltyQAOA")], "ar_feas"),
        ("PC-QAOA^{V-GB} vs. QAOA+ (p=1)", data.q_obs.loc[data.q_obs["condition"].eq(r"PC-QAOA$^{\mathrm{V-GB}}$")], data.q_obs.loc[data.q_obs["condition"].eq("QAOA+, $p=1$")], "p_optimal"),
        ("PC-QAOA^{LR-GB} vs. QAOA+ (p=1)", data.q_obs.loc[data.q_obs["condition"].eq(r"PC-QAOA$^{\mathrm{LR-GB}}$")], data.q_obs.loc[data.q_obs["condition"].eq("QAOA+, $p=1$")], "p_optimal"),
        ("PC-QAOA^{V-GB} vs. GM-QAOA (p=5)", data.gm_obs.loc[data.gm_obs["method"].eq("V-GB")], data.gm_obs.loc[data.gm_obs["method"].eq("GM-QAOA")], "p_optimal"),
        ("PC-QAOA^{LR-GB} vs. GM-QAOA (p=5)", data.gm_obs.loc[data.gm_obs["method"].eq("LR-GB")], data.gm_obs.loc[data.gm_obs["method"].eq("GM-QAOA")], "p_optimal"),
    ]
    rows = []
    for name, a, b, metric in comparisons:
        mean, hw, lo, hi = _clustered_diff(a, b, metric)
        rows.append({
            "Comparison": name,
            "Metric": metric,
            "Paired Diff (50 clusters)": f"{mean:+.4f} ± {hw:.4f}",
            "95% CI Low": round(lo, 4),
            "95% CI High": round(hi, 4),
            "Significant (>0)": lo > 0,
        })
    return pd.DataFrame(rows)


def verify_headline_numbers(data: PaperData) -> None:
    """Assert key headline numbers match the published manuscript within rounding tolerance."""
    eq5 = data.equal_layer.loc[data.equal_layer["depth"].eq(5)]
    pc5 = eq5.loc[eq5["method"].eq("PC-QAOA")]
    pen5 = eq5.loc[eq5["method"].eq("PenaltyQAOA")]
    assert abs(pc5["p_optimal"].mean() - 0.2573374) < 1e-4
    assert abs(pen5["p_optimal"].mean() - 0.0116) < 1e-4
    assert abs(pc5["ar_feas"].mean() - 0.7198154927744326) < 1e-4
    assert abs(data.q_obs.loc[data.q_obs["condition"].eq(r"PC-QAOA$^{\mathrm{V-GB}}$"), "p_optimal"].mean() - 0.3410814) < 1e-4
    assert abs(data.q_obs.loc[data.q_obs["condition"].eq(r"PC-QAOA$^{\mathrm{LR-GB}}$"), "p_optimal"].mean() - 0.3428166) < 1e-4
    assert abs(data.gm_obs.loc[data.gm_obs["method"].eq("V-GB"), "p_optimal"].mean() - 0.4064662) < 1e-4
    assert abs(data.gm_obs.loc[data.gm_obs["method"].eq("LR-GB"), "p_optimal"].mean() - 0.3486902) < 1e-4
    assert abs(data.gm_obs.loc[data.gm_obs["method"].eq("GM-QAOA"), "p_optimal"].mean() - 0.3801) < 1e-4
