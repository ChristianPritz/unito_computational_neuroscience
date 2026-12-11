"""Spyder workflow: vary only synaptic strengths in a reduced pyloric circuit.

Run this file in the ``neurosim`` conda environment. The paper and original
templates are in ``template/``. Results are written to ``results/``.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import plot_neuron_network


HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE / "code"))
from stg_circuit import simulate_circuit
from stg_analysis import score_rhythm, plot_traces, plot_synapses, plot_sweep
from simulation_loop import sim_loop, matrices_from_row

# 1. Synaptic starting values [source, target], in nS. Intrinsic parameters
# are fixed in code/stg_circuit.py for every trial. Rows/columns: AB/PD, LP, PY.
# Edit these arrays directly to choose a new starting circuit.

#

FAST_START_NS = np.array([[0, 7, 1],
                          [1, 0, 0.1],
                          [0, 20, 0]], dtype=float)

SLOW_START_NS = np.array([[0, 1, 10],
                          [0, 0, 0],
                          [0, 0, 0]], dtype=float)

# Paper's sampled levels. Connections targeting PY also had a 1 nS level.
# These are the simulation ranges input to AB/PD neurons and LP neurons are kept separately from inputs to PY neurons so the special range of PY neurons from the Paper can be simulated. 
SYNAPSE_VALUES_NS = np.arange(0,150.2,0.2)#(0, 3, 10, 30, 100)
PY_TARGET_VALUES_NS = np.arange(0,150.2,0.2)#(0, 1, 3, 10, 30, 100)
VARY_EXISTING_ONLY = True  # False explores new off-diagonal FAST/SLOW edges.

# 2. Simulation and sweep settings. Random design samples all seven strengths
# independently. "one_at_a_time" checks each edge across the paper values.
DESIGN = "random"
N_SIMS = 40000                 # Includes the baseline as trial 0 for random design.
N_JOBS = 24                  # Separate processes; set to 1 for debugging.
SEED = None
DURATION_S = 7.0
DT_MS = 0.1
TRANSIENT_S = 3.0  # Paper allows 3 s for the network to settle.
OUTPUT_DIR = HERE / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

# 3. Plot settings. "auto" x/y limits span all configured synaptic levels,
# including unsampled extremes. Limits may also be a pair, e.g. (0, 30),
# or a dict keyed by a connection name for different limits per plot.
PLOT_SETTINGS = {
    "mode": "heatmap",             # Change to "heatmap" for binned comparisons.
    "score_field": "score", # 0–15 Table 1 features; "score" is sequence 0–6.
    "xlim": "auto",
    "ylim": "auto",
    "color_range": "auto",      # Or (min, max) for score/heatmap colors.
    "heatmap_metric": "pyloric_like_rate",  # Or "compliant_rate", "mean_score".
    "heatmap_bins": 30,
    # For exploratory layouts, replace a pair with e.g. ("fast_py_ab", "slow_lp_ab").
    "pairs": (("fast_ab_lp", "fast_ab_py"),
              ("fast_lp_ab", "fast_lp_py"),
              ("fast_py_lp", "fast_lp_py"),
              ("slow_ab_lp", "slow_ab_py")),
    "hist_edges": ("fast_ab_lp", "fast_ab_py", "fast_lp_ab",
                   "fast_lp_py", "fast_py_lp", "slow_ab_lp", "slow_ab_py"),
    "hist_filter": "pyloric_like",  # Or "compliant" for strict Table 1 matches.
    "hist_ylim": "auto",
    "num_bins_histogram": 15,
    "synapse_color_range": (0, max(*SYNAPSE_VALUES_NS,
                                   *PY_TARGET_VALUES_NS,
                                   float(FAST_START_NS.max()),
                                   float(SLOW_START_NS.max()))),
}
print("FAST starting conductances [source, target] (nS):\n", FAST_START_NS)
print("SLOW starting conductances [source, target] (nS):\n", SLOW_START_NS)
print("Sampled levels (nS):", SYNAPSE_VALUES_NS,
      "| PY target levels (nS):", PY_TARGET_VALUES_NS)

# 4. Compare isolated and connected cells before the sweep.
isolated = simulate_circuit(np.zeros((3, 3)), np.zeros((3, 3)),
                            duration_s=DURATION_S, dt_ms=DT_MS)
baseline = simulate_circuit(FAST_START_NS, SLOW_START_NS,
                            duration_s=DURATION_S, dt_ms=DT_MS)
baseline_metrics = score_rhythm(baseline["spikes_s"], transient_s=TRANSIENT_S)
print(f"Baseline AB/PD → LP → PY: sequence {baseline_metrics['score']}/6, "
      f"TABLE 1 {baseline_metrics['paper_score']}/15, "
      f"PYLORIC-LIKE={baseline_metrics['pyloric_like']}, "
      f"PAPER COMPLIANT={baseline_metrics['compliant']}")

plot_traces(isolated, "Isolated cells", OUTPUT_DIR / "isolated_cells.png")
plot_traces(baseline, "Baseline AB/PD → LP → PY", OUTPUT_DIR / "baseline_rhythm.png")
plot_synapses(FAST_START_NS, SLOW_START_NS,
              OUTPUT_DIR / "baseline_synapses.png",
              color_range=PLOT_SETTINGS["synapse_color_range"])


# 5. Sweep synaptic conductances; outputs include a live progress bar and
# compliant count, stg_sweep.csv and stg_sweep.npz.
rows = sim_loop(n_sims=N_SIMS, design=DESIGN, seed=SEED, n_jobs=N_JOBS,
                duration_s=DURATION_S, dt_ms=DT_MS, transient_s=TRANSIENT_S,
                values_nS=SYNAPSE_VALUES_NS,
                py_values_nS=PY_TARGET_VALUES_NS,
                baseline_fast=FAST_START_NS, baseline_slow=SLOW_START_NS,
                vary_existing_only=VARY_EXISTING_ONLY,
                output_dir=OUTPUT_DIR)
print(f"PYLORIC-LIKE circuits: {rows['pyloric_like'].sum()}/{len(rows)}")
print(f"PAPER COMPLIANT circuits: {rows['compliant'].sum()}/{len(rows)}")

# 6. Score comparisons and histograms as in the template workflow.
figures = plot_sweep(rows, OUTPUT_DIR, settings=PLOT_SETTINGS,
                     values_nS=SYNAPSE_VALUES_NS,
                     py_values_nS=PY_TARGET_VALUES_NS)

# 7. Show one PAPER COMPLIANT circuit, or a PYLORIC-LIKE example.

compliance_type = "compliant" #"pyloric_like" or "compliant"

candidates = rows.iloc[1:]
matches = candidates.loc[candidates[compliance_type]]

if matches.empty:
    matches = candidates.loc[candidates[compliance_type]]
idcs = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]

for idx in idcs:
    example = None if matches.empty else matches.iloc[idx]
    if example is not None:
        fast, slow = matrices_from_row(example)
        simulation = simulate_circuit(fast, slow, duration_s=DURATION_S, dt_ms=DT_MS)
        label = "PAPER COMPLIANT" if example["compliant"] else "PYLORIC-LIKE"
        plot_traces(simulation, f"{label} circuit #{example['trial']}",
                    OUTPUT_DIR / "example_compliant_rhythm.png")
        plot_synapses(fast, slow, OUTPUT_DIR / "example_compliant_synapses.png",
                      color_range=PLOT_SETTINGS["synapse_color_range"])
        plt.show()
        
        # RGB colours: fast = blue, slow = orange
        colors = np.array([
            [255, 128, 178],
            [135, 205, 222]
        ])
        colors = colors/255
        
        # Node positions
        positions = np.array([
            [1, 0.5],
            [0, 1],
            [0, 0]
        ])
        
        with_range_mapping = {"matrix_values":[0,150],"arrow_width":[1,15]}
        
        # Plot
        fig, ax = plot_neuron_network(
            neuron_names=['AB','LP','PY'],
            A_fast=fast,
            A_slow=slow,
            colors=colors,
            width_range=with_range_mapping,
            positions=positions,
            title="",
        )
        
        plt.show()


