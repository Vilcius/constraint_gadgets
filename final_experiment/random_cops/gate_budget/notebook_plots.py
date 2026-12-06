"""Compact read-only gate-budget figures shared by both benchmark notebooks."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t
from IPython.display import display
from final_experiment.random_cops.gate_budget.plot_style import (
    FigureWriter, plot_interval,VGB_LABEL,RAMP_LABEL,VGB_COLOR,RAMP_COLOR,QAOA_COLOR,GM_COLOR)

METRICS=[('p_optimal',r'$P(\mathrm{opt})$'),('p_feasible',r'$P(\mathrm{feas})$'),
         ('ar_feas',r'$\mathrm{AR}_{\mathrm{feas}}$')]


def stats(frame,value):
    result=frame.groupby('n_x')[value].agg(['mean','std','count']).reset_index()
    result['ci95']=t.ppf(.975,result['count']-1)*result['std']/np.sqrt(result['count'])
    return result


def prepare_qaoa(budgets,results,ramp):
    frame=results[results.method.isin(['PC-QAOA (StatePrep)','QAOA+'])].copy()
    frame['condition']=frame.method.map({'PC-QAOA (StatePrep)':'V-GB','QAOA+':'Reference'})
    frame['optimization_seconds']=frame['uncompiled_total_optimization_seconds']
    extra=ramp[ramp.method=='PC-QAOA (StatePrep)'].copy()
    extra['condition']='LR-GB'
    return pd.concat([frame,extra],ignore_index=True)


def prepare_gm(results):
    frame=results.copy()
    frame['condition']=frame.method.map({'PC-QAOA':'V-GB','PC-QAOA (Linear Ramp)':'LR-GB','GM-QAOA':'Reference'})
    frame['optimization_seconds']=frame['optimize_seconds']
    return frame


def render(budgets,frame,reference,directory):
    """No synthesis, simulation, fitting, or optimization is launched here."""
    budgets=budgets[budgets.method=='pcqaoa_stateprep'].copy()
    if budgets.empty:
        print(reference+': gate-count tables are not available yet.');return
    writer=FigureWriter(directory,latex=True,display_inline=True)
    reference_label='GM-QAOA, $p=5$' if reference=='GM-QAOA' else 'QAOA+, $p=1$'
    colors={'V-GB':VGB_COLOR,'LR-GB':RAMP_COLOR,'Reference':GM_COLOR if reference=='GM-QAOA' else QAOA_COLOR}
    labels={'V-GB':VGB_LABEL,'LR-GB':RAMP_LABEL,'Reference':reference_label}
    markers={'V-GB':'s','LR-GB':'^','Reference':'D'}
    order=['V-GB','LR-GB','Reference']
    frame=frame[frame.condition.isin(order)].copy() if not frame.empty else frame
    if not frame.empty and frame.duplicated(['instance_id','condition']).any():
        raise ValueError('Duplicate observations in the combined study.')
    print(reference_label,'budget:',len(budgets),'planned COPs')
    display(budgets.groupby('n_x').target_depth.agg(['count','min','median','max']))
    if not frame.empty:
        print('Available observations per curve and decision size:')
        display(frame.groupby(['n_x','condition']).instance_id.nunique().unstack(fill_value=0))
    # 1. All allocated depths, including explicit minimum-layer exceptions.
    edges=[0,1,5,10,25,50,100,250,500]
    while edges[-1]<budgets.target_depth.max():edges.append(edges[-1]*2)
    bins=[str(b) if a+1==b else f'{a+1}–{b}' for a,b in zip(edges[:-1],edges[1:])]
    regular=budgets[~budgets.minimum_depth_overrun.astype(bool)]
    exceptions=budgets[budgets.minimum_depth_overrun.astype(bool)]
    a=pd.cut(regular.target_depth,edges,labels=bins).value_counts(sort=False).to_numpy()
    b=pd.cut(exceptions.target_depth,edges,labels=bins).value_counts(sort=False).to_numpy()
    assert int(a.sum()+b.sum())==len(budgets)
    fig,ax=plt.subplots(figsize=(7.5,4.2));x=np.arange(len(bins))
    ax.bar(x,a,color=VGB_COLOR,label=VGB_LABEL)
    if b.sum():ax.bar(x,b,bottom=a,color='#777777',hatch='///',label='Minimum-Layer Exception')
    ax.set_xticks(x,bins,rotation=25)
    ax.set(xlabel=r'Allocated Layers ($p$)',ylabel='COP Count',title='COP Count vs. Allocated Layers')
    ax.legend(frameon=False);writer.save(fig,'allocated_layers')
    # 2–4. Three curves; no shallower-depth substitution for unfinished targets.
    for metric,ylabel in METRICS:
        fig,ax=plt.subplots(figsize=(7.0,4.2));shown=False
        for condition in order:
            group=frame[frame.condition==condition] if not frame.empty else pd.DataFrame()
            if group.empty:continue
            s=stats(group,metric)
            plot_interval(ax,s.n_x,s['mean'],yerr=s.ci95.fillna(0),color=colors[condition],
                          marker=markers[condition],label=labels[condition]);shown=True
        if shown:
            ax.set(xlabel=r'Problem Size ($n$)',ylabel=ylabel,title=ylabel+' vs. Problem Size')
            ax.set_xticks(sorted(budgets.n_x.unique()));ax.legend(frameon=False)
            writer.save(fig,metric+'_by_size')
        else:plt.close(fig)
    # 5. Circuit counts apply to both angle-setting schedules.
    fig,ax=plt.subplots(figsize=(7.0,4.2))
    for value,label,color,marker in [('actual_gates',VGB_LABEL,VGB_COLOR,'s'),
                                    ('gate_budget',reference_label,colors['Reference'],'D')]:
        s=stats(budgets,value)
        plot_interval(ax,s.n_x,s['mean'],yerr=s.ci95.fillna(0),color=color,marker=marker,label=label)
    ax.set(xlabel=r'Problem Size ($n$)',ylabel='Total Gates',title='Total Gates vs. Problem Size',yscale='log')
    ax.set_xticks(sorted(budgets.n_x.unique()));ax.legend(frameon=False);writer.save(fig,'total_gates_by_size')
    # 6. Ramps perform no angle optimization, so no zero-time ramp curve is drawn.
    fig,ax=plt.subplots(figsize=(7.0,4.2));shown=False
    for condition in ('V-GB','Reference'):
        group=frame[(frame.condition==condition)&(frame.optimization_seconds>0)] if not frame.empty else pd.DataFrame()
        if group.empty:continue
        s=stats(group,'optimization_seconds')
        plot_interval(ax,s.n_x,s['mean'],yerr=s.ci95.fillna(0),color=colors[condition],
                      marker=markers[condition],label=labels[condition]);shown=True
    if shown:
        ax.set(xlabel=r'Problem Size ($n$)',ylabel='Total Optimization Time (s)',
               title='Total Optimization Time vs. Problem Size',yscale='log')
        ax.set_xticks(sorted(budgets.n_x.unique()));ax.legend(frameon=False)
        writer.save(fig,'optimization_time_by_size')
    else:plt.close(fig)
    # Paired inference stays paired even while curve coverage is incomplete.
    paired=[]
    if not frame.empty:
        ref=frame[frame.condition=='Reference']
        for condition in ('V-GB','LR-GB'):
            comparison=frame[frame.condition==condition].merge(ref,on='instance_id',suffixes=('_pc','_ref'),validate='one_to_one')
            for metric,label in METRICS:
                difference=(comparison[metric+'_pc']-comparison[metric+'_ref']).dropna()
                n=len(difference)
                paired.append(dict(Method=labels[condition],Metric=label,COPs=n,
                    Mean_Difference=difference.mean(),CI95_Half_Width=t.ppf(.975,n-1)*difference.std(ddof=1)/np.sqrt(n) if n>1 else np.nan))
        display(pd.DataFrame(paired))
        if 'overlap_level' in frame:
            display(frame.groupby(['condition','overlap_level'])[[m for m,_ in METRICS]].mean())
    print('Figures:',writer.directory)
