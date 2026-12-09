# Reduced pyloric circuit course model

Run `workflow_sim_STG.py` in Spyder with the `neurosim` conda environment, or open
`sim_STG.ipynb` in JupyterLab. In Colab, upload the complete `neurosim_ii` folder
to `/content/neurosim_ii` and run the notebook from top to bottom. The notebook
installs the packages in `requirements.txt`; the scripts use Brian2, SciPy,
Joblib, NumPy, Matplotlib and pandas. `sim_loop` returns a pandas DataFrame,
and the two workflows use DataFrame indexing for the results.

The code combines AB and PD into one pacemaker and has LP and PY followers.
Intrinsic channel densities, kinetics and initial state are fixed across the
sweep. The seven paper-inspired inhibitory connections are sampled in nS.
Fast and slow synapses use the paper's reversal potentials (−70 and −80 mV),
release threshold (−35 mV), slope (5 mV) and decay times (40 and 100 ms).
The discrete conductance choices are 0, 3, 10, 30 and 100 nS, with an
additional 1 nS choice for connections onto PY. The baseline weights and
intrinsic densities are tuned for this reduced classroom model; they do not
replicate a particular parameter set from the paper.

Both entry points display editable FAST and SLOW 3×3 matrices, the two sampled
conductance lists, `VARY_EXISTING_ONLY`, and `PLOT_SETTINGS`. Matrix rows are
sources and columns are targets in AB/PD, LP, PY order. With the default
`VARY_EXISTING_ONLY=True`, initially zero entries stay zero; eligible nonzero
connections can still be sampled as zero. Set it to `False` to sample all
off-diagonal FAST and SLOW connections, including new layouts. Self-connections
are never sampled. The random design includes the baseline as trial 0; the
one-at-a-time design checks each eligible edge across its configured levels.

`PLOT_SETTINGS` switches conductance comparisons between scatter and heatmap,
controls x/y limits and color limits, and sets heatmap bins and metric. The
`"auto"` x/y option spans the full configured variation range even if the
random sweep does not sample an extreme. Heatmap cells show either the fraction
that is PAPER COMPLIANT, the PYLORIC-LIKE fraction, or a mean score. Histograms
default to PYLORIC-LIKE counts by discrete conductance level, with a settings
switch for strict PAPER COMPLIANT counts. `results/stg_sweep.csv` and NPZ hold
all FAST/SLOW matrices, both scores, and rhythm features.
`results/stg_conductance_summary.csv` gives counts and match rates by
conductance; the workflow also saves voltage/raster traces and figures.

The six-point `score` diagnoses the repeated AB/PD → LP → PY sequence.
`pyloric_like` requires the ordered bursts in each analyzed cycle.
`paper_score` counts how many of the paper's 15 Table 1 experimental
ranges are met by the measured cycle features. `compliant` requires a
PYLORIC-LIKE rhythm and all 15 ranges. The paper allowed 3 seconds for the
network to settle; the default course workflow now does the same. This is a
teaching approximation: the intrinsic cells are fixed and their baseline
is triphasic but does not meet all 15 Table 1 ranges. The original study used
many different intrinsic model neurons and far more circuits, so its
conductance preferences are not expected to match this reduced model exactly.

The paper reports that SLOW AB/PD → PY often has **high** conductance in
PYLORIC networks, while SLOW AB/PD → LP tends to be weak and FAST LP → PY
tends to be weak. The code does not force those preferences; it reports which
combinations emerge from the model and score. Existing CSV/NPZ files from an
earlier run use the old six-point compliance rule and must be regenerated to
compare with the new `paper_score` and `compliant` columns.

Reference: Prinz AA, Bucher D, Marder E (2004), [Similar network activity from
disparate circuit parameters](https://www.nature.com/articles/nn1352),
*Nature Neuroscience* 7, 1345–1352, doi:10.1038/nn1352.
