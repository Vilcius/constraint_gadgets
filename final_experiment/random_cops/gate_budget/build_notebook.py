"""Build the compact original-500-COP gate-budget notebook."""
from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parents[3]
CELLS = [('markdown',
  '# Gate-Budget Comparisons: Original 500 COPs\n'
  '\n'
  'This notebook reads the original 500-COP dataset. GM-QAOA at $p=5$ and QAOA+ at $p=1$ define '
  'separate circuit gate budgets. Each comparison includes '
  '$\\mathrm{PC\\text{-}QAOA}^{\\mathrm{V\\text{-}GB}}$ and '
  '$\\mathrm{PC\\text{-}QAOA}^{\\mathrm{LR\\text{-}GB}}$ at their allocated depths.\n'
  '\n'
  'No training, simulation or resource estimation starts here. Figures use the manuscript notation, '
  'colors, markers and Beamer-style sans-serif fonts. Shaded bands are pointwise 95% Student-$t$ '
  'intervals across COPs.\n'
  '\n'
  'While runs are incomplete, curves can contain different COPs. The coverage table reports the '
  'contributing count at every size. Use the paired-difference tables to compare methods on identical '
  'COPs; missing deep targets are never replaced by shallower results.'),
 ('code',
  'from pathlib import Path\n'
  'import os,sys,json,importlib\n'
  'from types import SimpleNamespace\n'
  'REPO=next(p for p in [Path.cwd(),*Path.cwd().parents,Path.cwd()/"code-tuning"]\n'
  '          if (p/"final_experiment/random_cops/config.json").exists())\n'
  'sys.path.insert(0,str(REPO))\n'
  'HERE=REPO/"final_experiment/random_cops"\n'
  'os.environ.setdefault("MPLCONFIGDIR",str(HERE/".cache/matplotlib"))\n'
  'from IPython.display import display\n'
  'import pandas as pd\n'
  'from final_experiment.random_cops.gate_budget import notebook_plots\n'
  'notebook_plots=importlib.reload(notebook_plots)\n'
  'from final_experiment.random_cops.gate_budget import gm_analysis\n'
  'gm_analysis=importlib.reload(gm_analysis)\n'
  'from final_experiment.random_cops.gate_budget.budgets import budget_table\n'
  'from final_experiment.random_cops.gate_budget.analysis import load_comparisons\n'
  'from final_experiment.random_cops.gate_budget.gm_analysis import load_gm_comparison\n'
  'from final_experiment.random_cops.calibrated_linear_ramp.analysis import load_results as '
  'load_ramps\n'
  'readers=SimpleNamespace(\n'
  '    budget_table=budget_table,\n'
  '    load_gm_comparison=load_gm_comparison,\n'
  '    load_comparisons=lambda '
  'output,budgets,refs:load_comparisons(HERE/"results/gate_budget",budgets,refs),\n'
  '    load_linear_ramp_results=lambda '
  'output,budgets,refs:load_ramps(HERE/"results/gate_budget_linear_ramp_calibrated",budgets,refs))\n'
  'FIGURES=HERE/"results/gate_budget/figures/compact"\n'
  'manifest=json.loads((HERE/"artifacts/manifest.json").read_text())\n'
  'references={r["id"]:r for r in manifest["instances"]}\n'
  'print("Dataset:",len(references),"COPs")\n'
  'print("Figure Directory:",FIGURES)\n'),
 ('markdown',
  '## GM-QAOA Comparison Progress\n'
  '\n'
  'The GM-QAOA comparison loads independently of QAOA+. Completed and pending counts refer to the '
  'original dataset.'),
 ('code',
  'gm_budgets,gm_results,gm_progress=readers.load_gm_comparison()\n'
  'gm_frame=notebook_plots.prepare_gm(gm_results)\n'
  'planned=gm_budgets[gm_budgets.method=="pcqaoa_stateprep"].instance_id.nunique()\n'
  'display(pd.DataFrame([{"Condition":condition,"Expected":planned,\n'
  '    "Available":gm_frame.loc[gm_frame.condition==condition,"instance_id"].nunique(),\n'
  '    "Remaining":planned-gm_frame.loc[gm_frame.condition==condition,"instance_id"].nunique()}\n'
  '    for condition in ("Reference","V-GB","LR-GB")]))'),
 ('markdown',
  '## Five-Layer GM-QAOA Gate Budget\n'
  '\n'
  'The layer allocation includes initial preparation and every cost and mixer operation in $\\mathcal '
  'G=\\{RX,RY,RZ,H,X,Y,Z,T,S,\\mathrm{CNOT}\\}$. Both PC-QAOA schedules use the same circuit gate '
  'counts. Optimization time includes all optimized depths through the selected target, using '
  'uncompiled measurements.'),
 ('code', 'notebook_plots.render(gm_budgets,gm_frame,"GM-QAOA",FIGURES/"gm_p5")'),
 ('markdown',
  '## QAOA+ Comparison Progress\n'
  '\n'
  'This section reads the one-layer QAOA+ reference and its corresponding PC-QAOA budget results.'),
 ('code',
  'q_budgets=readers.budget_table(reference_depths=(1,))\n'
  'q_results,q_progress=readers.load_comparisons(None,q_budgets,references)\n'
  'q_ramp,q_ramp_progress=readers.load_linear_ramp_results(None,q_budgets,references)\n'
  'q_frame=notebook_plots.prepare_qaoa(q_budgets,q_results,q_ramp)\n'
  'planned=q_budgets[q_budgets.method=="pcqaoa_stateprep"].instance_id.nunique()\n'
  'display(pd.DataFrame([{"Condition":condition,"Expected":planned,\n'
  '    "Available":q_frame.loc[q_frame.condition==condition,"instance_id"].nunique(),\n'
  '    "Remaining":planned-q_frame.loc[q_frame.condition==condition,"instance_id"].nunique()}\n'
  '    for condition in ("Reference","V-GB","LR-GB")]))'),
 ('markdown',
  '## One-Layer QAOA+ Gate Budget\n'
  '\n'
  'The same whole-layer allocation applies, with a minimum of one PC-QAOA layer. Gray hatching '
  'identifies cases where that minimum already exceeds the reference budget. Gate-count figures apply '
  'to both schedules; ramps have no angle-optimization time.'),
 ('code', 'notebook_plots.render(q_budgets,q_frame,"QAOA+",FIGURES/"qaoa_p1")')]


CALIBRATION_MARKDOWN='## Calibrated Linear Ramp\n\nBoth reference budgets use the same strict linear schedule. At layer $\\ell=1,\\ldots,p$,\n\n$$g_\\ell=\\frac{1.6}{\\sigma_0}\\frac{\\ell}{p},\\qquad b_\\ell=0.9\\frac{p-\\ell+1}{p},\\qquad\n\\sigma_0=\\sqrt{\\langle H_C^2\\rangle_{\\psi_0}-\\langle H_C\\rangle_{\\psi_0}^2}.$$\n\nThe cost unitary is $e^{-ig_\\ell H_C}$. The native cost angle is $2g_\\ell$; Grover operations use $e^{i2b_\\ell P_j}$, free-X operations use $e^{ib_\\ell X}$, and XY operations retain their generator convention. Zero variance falls back to the maximum absolute nonidentity Hamiltonian coefficient. Initial-state variance includes the full cost Hamiltonian, penalties, and slack register.\n\nThe schedule was chosen using the original QAOA+ gate budgets: primary constraints were split into training, validation, and testing groups, with 300, 100, and 100 COPs. The highest-validation strict linear candidate had amplitudes $1.6$ and $0.9$. These settings are transferred to the GM-QAOA budgets without retuning. No optimum is used to set angles on evaluation COPs. The previous ramp remains at its original paths and is not loaded here. All cases, including $p=1$, use the calibrated angles. There is no angle optimization or circuit JIT compilation.\n\nCalibration details and the distinction between calibration and held-out results are in `final_experiment/random_cops/calibrated_linear_ramp/MANUSCRIPT_HANDOFF.md`.'
CELLS.insert(2,("markdown",CALIBRATION_MARKDOWN))

def main():
    cells=[nbformat.v4.new_markdown_cell(source) if kind=='markdown' else
           nbformat.v4.new_code_cell(source) for kind,source in CELLS]
    notebook=nbformat.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3'}})
    path=ROOT/'final_experiment/random_cops/notebooks/gate_budget_results.ipynb'
    nbformat.write(notebook,path)
    print(path)


if __name__=='__main__':main()
