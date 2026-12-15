import json
from pathlib import Path


def md_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


NOTEBOOK = {
    "cells": [
        md_cell(
            """# Minimal AB/PD Parameter Sweep

This notebook starts from the minimal AB/PD bursting model in
`neurosim_i/ODE.ipynb` and sweeps two intrinsic conductances:

- `g_K_slow` from `4` to `10` mS/cm² with `6` evenly spaced samples
- `g_leak` from `0.3` to `2.0` mS/cm² with `6` evenly spaced samples

To keep the sweep practical, all 36 parameter combinations are simulated in one
Brian2 population. The synaptic perturbation is disabled so the measurements
reflect intrinsic bursting only.
"""
        ),
        code_cell(
            """import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brian2 import (
    Hz,
    NeuronGroup,
    SpikeMonitor,
    cm,
    defaultclock,
    mV,
    ms,
    msiemens,
    nF,
    prefs,
    run,
    second,
    start_scope,
)

prefs.codegen.target = "numpy"
plt.style.use("default")
"""
        ),
        code_cell(
            '''g_k_slow_values = np.linspace(4.0, 10.0, 6)
g_leak_values = np.linspace(0.3, 2.0, 6)

parameter_grid = pd.DataFrame(
    [
        {"g_K_slow": g_k_slow, "g_leak": g_leak}
        for g_leak in g_leak_values
        for g_k_slow in g_k_slow_values
    ]
)

conditions = {
    "TIME_STEP": 0.3 * ms,
    "INITIAL_VOLTAGE": -55 * mV,
    "FIRING_THRESHOLD": -20 * mV,
}

settling_time = 2 * second
record_duration = 6 * second

equations = """
dv/dt = (I_Na + I_K + I_leak + I_syn)/C : volt
I_Na = g_Na*m**3*h*(E_Na-v)*area : amp
I_K = (g_K_fast*n**4 + g_K_slow*q)*(E_K-v)*area : amp
I_leak = g_leak*(E_leak-v)*area : amp
I_syn = 0*amp : amp

dm/dt = alpha_m*(1-m) - beta_m*m : 1
dh/dt = alpha_h*(1-h) - beta_h*h : 1
dn/dt = alpha_n*(1-n) - beta_n*n : 1
alpha_m = 1/ms/exprel(-(v+40*mV)/(10*mV)) : Hz
beta_m  = 4/ms*exp(-(v+65*mV)/(18*mV)) : Hz
alpha_h = 0.07/ms*exp(-(v+65*mV)/(20*mV)) : Hz
beta_h  = 1/ms/(1+exp(-(v+35*mV)/(10*mV))) : Hz
alpha_n = 0.1/ms/exprel(-(v+55*mV)/(10*mV)) : Hz
beta_n  = 0.125/ms*exp(-(v+65*mV)/(80*mV)) : Hz

dq/dt = (q_inf-q)/tau_q : 1
q_inf = 1/(1+exp(-(v+45*mV)/(5*mV))) : 1

C : farad (constant)
area : meter**2 (constant)
g_Na : siemens/meter**2 (constant)
g_K_fast : siemens/meter**2 (constant)
g_K_slow : siemens/meter**2 (constant)
g_leak : siemens/meter**2 (constant)
E_Na : volt (constant)
E_K : volt (constant)
E_leak : volt (constant)
tau_q : second (constant)
"""


def estimate_burst_threshold(isi_s: np.ndarray) -> float | None:
    if isi_s.size == 0:
        return None

    median_isi = float(np.median(isi_s))
    max_isi = float(np.max(isi_s))
    if max_isi < max(0.12, 3.0 * median_isi):
        return None

    log_isi = np.sort(np.log10(isi_s))
    if log_isi.size < 2:
        return None

    gaps = np.diff(log_isi)
    gap_index = int(np.argmax(gaps))
    if gaps[gap_index] < 0.18:
        return None

    threshold_s = float(10 ** ((log_isi[gap_index] + log_isi[gap_index + 1]) / 2.0))
    return float(np.clip(threshold_s, 0.04, 1.5))


def analyze_bursts(spike_times_s: np.ndarray, duration_s: float, min_spikes_per_burst: int = 2) -> dict:
    spike_times_s = np.asarray(spike_times_s, dtype=float)
    if spike_times_s.size < min_spikes_per_burst:
        return {
            "burst_count": 0,
            "burst_frequency_hz": 0.0,
            "burst_duration_s": np.nan,
            "mean_spikes_per_burst": np.nan,
            "burst_isi_threshold_s": np.nan,
        }

    isi_s = np.diff(spike_times_s)
    threshold_s = estimate_burst_threshold(isi_s)
    if threshold_s is None:
        return {
            "burst_count": 0,
            "burst_frequency_hz": 0.0,
            "burst_duration_s": np.nan,
            "mean_spikes_per_burst": np.nan,
            "burst_isi_threshold_s": np.nan,
        }

    split_points = np.where(isi_s > threshold_s)[0] + 1
    burst_candidates = np.split(spike_times_s, split_points)
    bursts = [burst for burst in burst_candidates if burst.size >= min_spikes_per_burst]

    if not bursts:
        return {
            "burst_count": 0,
            "burst_frequency_hz": 0.0,
            "burst_duration_s": np.nan,
            "mean_spikes_per_burst": np.nan,
            "burst_isi_threshold_s": threshold_s,
        }

    burst_durations = np.array([burst[-1] - burst[0] for burst in bursts], dtype=float)
    spikes_per_burst = np.array([burst.size for burst in bursts], dtype=float)

    return {
        "burst_count": int(len(bursts)),
        "burst_frequency_hz": float(len(bursts) / duration_s),
        "burst_duration_s": float(np.mean(burst_durations)),
        "mean_spikes_per_burst": float(np.mean(spikes_per_burst)),
        "burst_isi_threshold_s": float(threshold_s),
    }
'''
        ),
        code_cell(
            """start_scope()
defaultclock.dt = conditions["TIME_STEP"]

cell_count = len(parameter_grid)
cells = NeuronGroup(
    cell_count,
    equations,
    method="exponential_euler",
    threshold="v > firing_threshold",
    refractory="v > firing_threshold",
    namespace={"firing_threshold": conditions["FIRING_THRESHOLD"]},
)

cells.v = conditions["INITIAL_VOLTAGE"]
for gate in ("m", "h", "n"):
    setattr(cells, gate, f"alpha_{gate}/(alpha_{gate} + beta_{gate})")
cells.q = "q_inf"

cells.C = 0.628 * nF
cells.area = 0.628e-3 * cm**2
cells.g_Na = 120 * msiemens / cm**2
cells.g_K_fast = 7 * msiemens / cm**2
cells.g_K_slow = parameter_grid["g_K_slow"].to_numpy() * msiemens / cm**2
cells.g_leak = parameter_grid["g_leak"].to_numpy() * msiemens / cm**2
cells.E_Na = 50 * mV
cells.E_K = -77 * mV
cells.E_leak = -40 * mV
cells.tau_q = 6 * second

run(settling_time)
spikes = SpikeMonitor(cells)
run(record_duration)

record_duration_s = float(record_duration / second)
results = []
for neuron_index, parameters in parameter_grid.iterrows():
    spike_mask = np.asarray(spikes.i) == neuron_index
    spike_times_s = np.asarray(spikes.t[spike_mask] / second, dtype=float)
    metrics = analyze_bursts(spike_times_s, record_duration_s)
    results.append(
        {
            "g_K_slow": float(parameters["g_K_slow"]),
            "g_leak": float(parameters["g_leak"]),
            "spike_count": int(spike_times_s.size),
            "mean_spike_rate_hz": float(spike_times_s.size / record_duration_s),
            **metrics,
        }
    )

results_df = pd.DataFrame(results)
results_df
"""
        ),
        code_cell(
            """frequency_map = results_df.pivot(index="g_leak", columns="g_K_slow", values="burst_frequency_hz")
duration_map = results_df.pivot(index="g_leak", columns="g_K_slow", values="burst_duration_s")

masked_duration_map = np.ma.masked_invalid(duration_map.to_numpy())
cmap_duration = plt.cm.magma.copy()
cmap_duration.set_bad(color="#d9d9d9")

fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

im0 = axes[0].imshow(
    frequency_map.to_numpy(),
    origin="lower",
    aspect="auto",
    cmap="viridis",
)
axes[0].set_title("Burst Frequency")
axes[0].set_xlabel("g_K_slow (mS/cm²)")
axes[0].set_ylabel("g_leak (mS/cm²)")
axes[0].set_xticks(np.arange(len(frequency_map.columns)), [f"{value:.1f}" for value in frequency_map.columns])
axes[0].set_yticks(np.arange(len(frequency_map.index)), [f"{value:.2f}" for value in frequency_map.index])
fig.colorbar(im0, ax=axes[0], label="Hz")

im1 = axes[1].imshow(
    masked_duration_map,
    origin="lower",
    aspect="auto",
    cmap=cmap_duration,
)
axes[1].set_title("Mean Burst Duration")
axes[1].set_xlabel("g_K_slow (mS/cm²)")
axes[1].set_ylabel("g_leak (mS/cm²)")
axes[1].set_xticks(np.arange(len(duration_map.columns)), [f"{value:.1f}" for value in duration_map.columns])
axes[1].set_yticks(np.arange(len(duration_map.index)), [f"{value:.2f}" for value in duration_map.index])
fig.colorbar(im1, ax=axes[1], label="s")

results_df.to_csv("results/minimal_abpd_parameter_sweep.csv", index=False)
fig.savefig("results/minimal_abpd_parameter_sweep_heatmaps.png", dpi=180, bbox_inches="tight")
plt.show()

results_df[["g_K_slow", "g_leak", "burst_frequency_hz", "burst_duration_s"]]
"""
        ),
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python (neurosim2)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    notebook_path = Path(__file__).resolve().parents[1] / "ABPD_parameter_sweep.ipynb"
    notebook_path.write_text(json.dumps(NOTEBOOK, indent=2))
    print(f"Wrote {notebook_path}")


if __name__ == "__main__":
    main()
