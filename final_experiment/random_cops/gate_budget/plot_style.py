"""Gate-budget plot labels and legends matching the current manuscript."""
import math
import numpy as np
from tuning.figure_style import FigureWriter as BaseFigureWriter

# manuscript/scripts/figure_palette.py: identical semantic colors.
VGB_COLOR='#009E73'
RAMP_COLOR='#E69F00'
QAOA_COLOR='#8B5FBF'
GM_COLOR='#E66100'
VGB_LABEL=r'PC-QAOA$^{\mathrm{V-GB}}$'
RAMP_LABEL=r'PC-QAOA$^{\mathrm{LR-GB}}$'
COLORS={'PC-QAOA (StatePrep)':VGB_COLOR,'PC-QAOA':'#0072B2',
        'QAOA+':QAOA_COLOR,'GM-QAOA':GM_COLOR}
MARKERS={'PC-QAOA (StatePrep)':'s','PC-QAOA':'o','QAOA+':'D','GM-QAOA':'D'}


def method_label(method,condition='Optimized',reference_depth=1):
    if method=='QAOA+':return f'QAOA+, $p={reference_depth}$'
    if method=='GM-QAOA':return 'GM-QAOA, $p=5$'
    if method not in ('PC-QAOA (StatePrep)','PC-QAOA'):return method
    label=RAMP_LABEL if condition=='Mixer-Scaled Ramp' else VGB_LABEL
    return label+(' (VCG)' if method=='PC-QAOA' else '')


def condition_style(method,condition='Optimized'):
    if method=='QAOA+':return QAOA_COLOR,'D'
    if method=='GM-QAOA':return GM_COLOR,'D'
    if condition=='Mixer-Scaled Ramp':return RAMP_COLOR, '^' if method!='PC-QAOA' else 'v'
    return COLORS[method],MARKERS[method]


def plot_interval(ax,x,y,yerr=None,**kwargs):
    """Opaque mean curves with the manuscript's pointwise 95% CI bands."""
    if 'xerr' in kwargs:
        return ax.errorbar(x,y,yerr=yerr,**kwargs)
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    color=kwargs.pop('color',None)
    for key in ('capsize','capthick','elinewidth','alpha'):kwargs.pop(key,None)
    kwargs.setdefault('markersize',4)
    if yerr is not None:
        ci=np.asarray(yerr,dtype=float)
        lower,upper=(y-ci,y+ci) if ci.ndim<2 else (y-ci[0],y+ci[1])
        ax.fill_between(x,lower,upper,color=color,alpha=.16,linewidth=0,zorder=1)
    return ax.plot(x,y,color=color,alpha=1,zorder=3,**kwargs)


def _display_label(label):
    if label=='PC-QAOA (StatePrep)':return VGB_LABEL
    if label=='PC-QAOA':return VGB_LABEL+' (VCG)'
    if label=='QAOA+':return 'QAOA+, $p=1$'
    if label=='GM-QAOA':return 'GM-QAOA, $p=5$'
    return label


def _legend_key(label):
    if r'\mathrm{V-GB}' in label:return 4 if '(VCG)' in label else 0
    if r'\mathrm{LR-GB}' in label:return 5 if '(VCG)' in label else 1
    if 'GM-QAOA' in label:return 2
    if 'QAOA+' in label:return 3
    return 6


def notation(text):
    if r'\mathrm{V-GB}' in text or r'\mathrm{LR-GB}' in text:return text
    for old,new in [('PC-QAOA (StatePrep)',VGB_LABEL),('PC-QAOA (Linear Ramp)',RAMP_LABEL)]:
        if old in text:return text.replace(old,new)
    return text.replace('PC-QAOA',VGB_LABEL)


class FigureWriter(BaseFigureWriter):
    """Keep house typography; place concise manuscript legends above the axes."""
    def save(self,figure,name):
        for ax in figure.axes:
            ax.set_xlabel(notation(ax.get_xlabel()))
            ax.set_ylabel(notation(ax.get_ylabel()))
            ax.set_title(notation(ax.get_title()))
            legend=ax.get_legend()
            if legend is None:continue
            handles=getattr(legend,'legend_handles',getattr(legend,'legendHandles',[]))
            labels=[_display_label(t.get_text()) for t in legend.get_texts()]
            pairs=list(zip(handles,labels))
            pairs=sorted(enumerate(pairs),key=lambda p:(_legend_key(p[1][1]),p[0]))
            if not pairs:continue
            handles,labels=zip(*(p[1] for p in pairs))
            columns=min(3,len(labels))
            ax.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,1.01),
                      ncol=columns,frameon=False,fontsize=8.5,columnspacing=1.3,
                      handletextpad=.5,handlelength=1.8)
            title=ax.get_title()
            if title:ax.set_title(title,pad=24+14*math.ceil(len(labels)/columns))
        return super().save(figure,name)
