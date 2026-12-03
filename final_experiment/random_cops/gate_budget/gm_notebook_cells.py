"""Notebook section for the separate GM-QAOA five-layer gate budget."""
MARKDOWN = r'''## PC-QAOA at the Gate Budget of Five-Layer GM-QAOA

GM-QAOA uses its saved optimized result at $p=5$. For each COP, PC-QAOA uses exact local StatePrep and the largest whole number of layers satisfying

$$G_{\mathrm{PC}}(p)=A+Bp\leq G_{\mathrm{GM}}(5),\qquad
p=\max\left(1,\left\lfloor\frac{G_{\mathrm{GM}}(5)-A}{B}\right\rfloor\right).$$

The linear-ramp variant uses the same target depths with the existing fixed mixer-scaled schedule, rerun for each target depth. It performs one forward circuit execution without angle optimization. Its line includes only completed ramp results.

Gate counts include initial preparation and all repeated operations, decomposed into $\{RX,RY,RZ,H,X,Y,Z,T,S,\mathrm{CNOT}\}$. These budgets permit 3–33 PC-QAOA layers; none requires the minimum-one-layer exception. The circuits, slack penalties, optimizer settings and measurements remain unchanged. There is no depth cap or circuit compilation.

Saved target depths are included immediately. Missing targets require optimization; shallower results are not substituted. The timing figures include all optimized depths through the target, using the current uncompiled timings for depths 1–5. The two methods can require different amounts of classical optimization despite similar circuit gate counts. Figures compare only COPs with both results. Bars show pointwise 95% Student-$t$ intervals across COPs.'''
CODE = r'''from final_experiment.random_cops.gate_budget.gm_analysis import load_gm_comparison
gm_budgets, gm_results, gm_progress = load_gm_comparison()
print(f"GM-QAOA p=5: {int((gm_results.method == 'GM-QAOA').sum())}/500 Available")
print(f"PC-QAOA Target Depths: {int(gm_budgets.target_depth.min())}–{int(gm_budgets.target_depth.max())}; "
      f"Median {gm_budgets.target_depth.median():g}")
display(gm_progress.groupby('status').size().rename('COPs').to_frame())
display(gm_budgets.groupby('n_x').target_depth.agg(['min','median','max','count']))
gm_writer = FigureWriter(OUTPUT/'figures/gm_p5', latex=True, display_inline=True)
gm_colors = {'PC-QAOA': METHOD_COLORS['PC-QAOA (StatePrep)'], 'GM-QAOA': '#C18A24', 'PC-QAOA (Linear Ramp)': METHOD_COLORS['QAOA+']}
gm_markers = {'PC-QAOA': 'P', 'GM-QAOA': 's', 'PC-QAOA (Linear Ramp)': '^'}
fig, ax = plt.subplots()
ax.hist(gm_budgets.target_depth, bins=np.arange(gm_budgets.target_depth.min()-.5,
        gm_budgets.target_depth.max()+1.5), color=gm_colors['PC-QAOA'], edgecolor='white')
ax.set(xlabel=r'PC-QAOA Layers ($p$)', ylabel='COP Count', title='COP Count vs. Target Layers')
gm_writer.save(fig, 'gm_p5_target_depths')
paired_ids = set(gm_results.loc[gm_results.method == 'PC-QAOA', 'instance_id']) & set(
    gm_results.loc[gm_results.method == 'GM-QAOA', 'instance_id'])
gm_paired = gm_results[gm_results.instance_id.isin(paired_ids)]
print(f'Paired COPs: {len(paired_ids)}/500')
print(f'Linear-Ramp Results: {int((gm_results.method == "PC-QAOA (Linear Ramp)").sum())}/500')
if paired_ids:
    display(gm_paired.groupby('method')[['p_optimal','p_feasible','ar_feas','optimize_seconds','actual_gates']].mean())
    for metric, ylabel in [*METRICS, ('optimize_seconds','Total Optimization Time (s)'),
                            ('actual_gates','Total Gates')]:
        fig, ax = plt.subplots()
        for method, group in gm_paired.groupby('method', sort=False):
            if metric == 'optimize_seconds' and method == 'PC-QAOA (Linear Ramp)': continue
            stats = mean_ci(group, 'n_x', metric)
            ax.errorbar(stats['n_x'], stats['mean'], yerr=stats['ci95'].fillna(0),
                        color=gm_colors[method], marker=gm_markers[method], capsize=3, label=method)
        if metric in ('optimize_seconds', 'actual_gates'): ax.set_yscale('log')
        ax.set(xlabel=r'Problem Size ($n$)', ylabel=ylabel, title=ylabel+' vs. Problem Size')
        ax.legend()
        gm_writer.save(fig, 'gm_p5_'+metric+'_size')
    gm_differences = []
    for metric, ylabel in METRICS:
        wide = gm_paired.pivot(index='instance_id', columns='method', values=metric).dropna()
        difference = wide['PC-QAOA']-wide['GM-QAOA']
        half = t.ppf(.975,len(difference)-1)*difference.std(ddof=1)/np.sqrt(len(difference)) if len(difference)>1 else np.nan
        gm_differences.append({'Metric':ylabel,'COPs':len(difference),
                               'Mean PC-QAOA Minus GM-QAOA':difference.mean(),'95% CI Half-Width':half})
    display(pd.DataFrame(gm_differences))
'''
