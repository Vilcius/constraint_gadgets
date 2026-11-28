"""The linear-ramp section shared by the existing notebook and its builder."""
MARKDOWN = r'''## Gate-Budget Linear Ramp with Mixer-Specific Angles

These runs use the same 500 COPs, VCG or StatePrep preparations, mixer gates,
penalties, slack registers, and gate-budget target depths as the optimized
comparison. Each COP is executed afresh, including one-layer cases. The QAOA+
reference is its saved uncompiled, optimized one-layer result.

For layers $\ell=1,\ldots,p$, the fixed schedule is

$$g_\ell=0.6\frac{\ell}{p},\qquad b_\ell=0.3\frac{p-\ell+1}{p}.$$

The native cost angle is $2g_\ell/C$, where $C$ is the largest absolute
nonidentity Pauli coefficient of the complete cost Hamiltonian, including penalty
and slack terms. A zero Hamiltonian uses $C=1$. The cost unitary is
$\exp(-ig_\ell H_C/C)$. The native mixer angles are:

| Mixer | Native Angle | Evolution |
|---|---|---|
| Grover Gadget | $\pi b_\ell$ | $\exp(+ib_\ell\lvert u\rangle\langle u\rvert)$ |
| Free-Qubit RX | $-2b_\ell$ | $\exp(+ib_\ell X)$ |
| XY Exchange | $b_\ell$ in the existing mixer | $\exp(+ib_\ell(XX+YY)/2)$ per exchange operation |

The schedule follows the fixed amplitudes in
[linear-ramp QAOA](https://arxiv.org/html/2405.09169v3). Its application to
Grover and XY mixers is an adaptation. The generators have different spectra;
these conversions do not make their dynamics identical or guarantee an adiabatic
path. The archived experiment passed the same native angle to every mixer. Its
results are excluded here.

There is no calibration, Adam optimization, gradient calculation, or compilation.
Each task executes its target circuit and draws 10,000 shots. Mean plots show
pointwise 95% Student-$t$ intervals across COPs. Colors identify methods; solid
lines identify optimized runs and dashed lines identify the mixer-scaled ramp.
Combined comparisons use common COPs only. Minimum-one-layer gate overruns remain
flagged and follow `INCLUDE_BUDGET_OVERRUNS`.

**Timing:** computation time is optimizer-update time for optimized runs and
schedule construction plus forward execution for ramp runs. It excludes preparation,
measurement, and checkpoint writes. Deep optimized totals combine measured
uncompiled prefix times with recorded extension times. The separate ramp run-time
figure includes preparation, schedule construction, execution, metrics, sampling,
and measured checkpoint writes. It excludes process startup, final file writes,
and offline VCG training. These are classical simulation timings.
'''

CODE = r'''from final_experiment.random_cops.gate_budget_linear_ramp.analysis import (
    load_results as load_linear_ramp_results, combined_results as combine_linear_ramp,
    paired_summary as linear_ramp_paired_summary, plot_results as plot_linear_ramp)
LINEAR_RAMP_OUTPUT=Path(os.environ.get("PCQAOA_GATE_BUDGET_LINEAR_RAMP_MIXER_SCALED_RESULTS",
                                     HERE/"results/gate_budget_linear_ramp_mixer_scaled"))
linear_ramp,linear_ramp_completion=load_linear_ramp_results(LINEAR_RAMP_OUTPUT,budgets,references)
for row in linear_ramp_completion.to_dict("records"):
    print(f"{row['Method']} Mixer-Scaled Ramp: {row['Completed']}/{row['Expected']} complete; "
          f"{row['Running']} running; {row['Failed']} failed; "
          f"{row['Interrupted']} interrupted; {row['Remaining']} remaining")
display(linear_ramp_completion)
linear_comparison=combine_linear_ramp(results,linear_ramp,INCLUDE_BUDGET_OVERRUNS)
if linear_ramp.empty:
    print("No full linear-ramp results yet. This notebook never launches runs.")
elif linear_comparison.empty:
    print("No common COPs have every displayed comparison available yet.")
else:
    print("Common Comparison COPs:",linear_comparison.instance_id.nunique())
    display(linear_ramp[["method","delta_gamma","delta_beta","mixer_convention"]].drop_duplicates())
    display(linear_comparison.groupby(["method","condition"])[
        ["p_optimal","p_feasible","ar_feas"]].mean())
    display(linear_ramp.groupby("method").agg(
        COPs=("instance_id","size"),Minimum_Depth_Overruns=("minimum_depth_overrun","sum"),
        Maximum_Depth=("target_depth","max")))
    summary=linear_ramp_paired_summary(linear_comparison)
    summary["Units"]=np.where(summary.Metric.isin(["p_optimal","p_feasible"]),
                              "Percentage Points","Ratio Units")
    probability_rows=summary.Metric.isin(["p_optimal","p_feasible"])
    summary.loc[probability_rows,["Mean_Difference","CI95_Half_Width"]]*=100
    display(summary)
    summary.to_csv(OUTPUT/"linear_ramp_mixer_scaled_paired_summary.csv",index=False)
    display(linear_comparison.groupby(["n_x","method","condition"]).computation_seconds
            .agg(["mean","median","max","count"]))
    display(linear_ramp.groupby("method")[["prepare_seconds","schedule_seconds",
        "forward_seconds","measurement_seconds","checkpoint_seconds","total_seconds"]]
        .agg(["mean","median","max","count"]))
    plot_linear_ramp(linear_comparison,linear_ramp,writer,COLORS,MARKERS)
'''
