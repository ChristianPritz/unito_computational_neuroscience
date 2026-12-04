"""Three-cell pyloric circuit built from minimal four-current neurons.

AB/PD is an intrinsic burster; LP and PY have the same Na, K, and leak current
equations with different parameters. Fast and slow inhibitory synapses connect
the cells. This is a qualitative teaching reduction of the circuit studied by
Prinz, Bucher & Marder (2004), not their published conductance set.
"""

# =============================================================================
# PART 1: IMPORTS AND IMPORTANT SETTINGS
# =============================================================================
import sys
from pathlib import Path

import numpy as np
from brian2 import Hz, cm, mV, ms, msiemens, nF, second

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from brian2_wrapper_tools import (
    CELL_NAMES, describe_rhythm, plot_circuit_results, simulate_minimal_circuit,
)

conditions = {
    "TIME_STEP": 0.05 * ms,
    "INITIAL_VOLTAGE": -55 * mV,
    "FIRING_THRESHOLD": -20 * mV,  # measurement only; no voltage reset
}
SAVE_PNG = False

# =============================================================================
# PART 2: CELL PROPERTIES AND CONNECTIONS
# =============================================================================
duration = 6 * second

# Shared values match workflow_ABPD_minimal.py. The slow K gate q supplies the
# recovery process needed for bursts; its parameters vary between cells.
common_properties = {
    "area": 0.628e-3 * cm**2,
    "C": 0.628 * nF,
    "g_Na": 120 * msiemens / cm**2,
    "g_K_fast": 7 * msiemens / cm**2,
    "g_leak": 0.5 * msiemens / cm**2,
    "E_Na": 50 * mV,
    "E_K": -77 * mV,
}
ABPD_properties = {
    **common_properties,
    "g_K_slow": 8 * msiemens / cm**2,
    "E_leak": -40 * mV,
    "tau_q": 6 * second,
    "q_half": -45 * mV,
}
LP_properties = {
    **common_properties,
    "g_K_slow": 6 * msiemens / cm**2,
    "E_leak": -42 * mV,
    "tau_q": 4 * second,
    "q_half": -45 * mV,
}
PY_properties = {
    **common_properties,
    "g_K_slow": 9 * msiemens / cm**2,
    "E_leak": -43 * mV,
    "tau_q": 5 * second,
    "q_half": -45 * mV,
}

# Rows are presynaptic sources; columns are postsynaptic targets.
# Cell order: AB/PD, LP, PY. Entries are synaptic strengths in nS.
# Fast inhibition has a -70 mV reversal and 40 ms decay. Slow inhibition has
# a -80 mV reversal and 100 ms decay. The weights are teaching-model settings.
fast_connections = np.array([
    [0, 100, 50],
    [10, 0, 5],
    [0, 150, 0],
], dtype=float)
slow_connections = np.array([
    [0, 20, 100],
    [0, 0, 0],
    [0, 0, 0],
], dtype=float)

# =============================================================================
# PART 3: THE SHARED FOUR-CURRENT EQUATIONS
# =============================================================================
equations = """
dv/dt = (I_Na + I_K + I_leak + I_syn)/C : volt
I_Na = g_Na*m**3*h*(E_Na-v)*area : amp
I_K = (g_K_fast*n**4 + g_K_slow*q)*(E_K-v)*area : amp
I_leak = g_leak*(E_leak-v)*area : amp
I_syn = g_fast*(-70*mV-v) + g_slow*(-80*mV-v) : amp
g_fast : siemens
g_slow : siemens

# Fast gates generate spikes.
dm/dt = alpha_m*(1-m) - beta_m*m : 1
dh/dt = alpha_h*(1-h) - beta_h*h : 1
dn/dt = alpha_n*(1-n) - beta_n*n : 1
alpha_m = 1/ms/exprel(-(v+40*mV)/(10*mV)) : Hz
beta_m  = 4/ms*exp(-(v+65*mV)/(18*mV)) : Hz
alpha_h = 0.07/ms*exp(-(v+65*mV)/(20*mV)) : Hz
beta_h  = 1/ms/(1+exp(-(v+35*mV)/(10*mV))) : Hz
alpha_n = 0.1/ms/exprel(-(v+55*mV)/(10*mV)) : Hz
beta_n  = 0.125/ms*exp(-(v+65*mV)/(80*mV)) : Hz

# The slow K gate builds during activity and decays during silence.
dq/dt = (q_inf-q)/tau_q : 1
q_inf = 1/(1+exp(-(v-q_half)/(5*mV))) : 1

# Each cell releases both fast and slow inhibition when depolarized.
ds_fast/dt = (s_release-s_fast)/tau_fast : 1
ds_slow/dt = (s_release-s_slow)/tau_slow : 1
s_release = 1/(1+exp((-35*mV-v)/(5*mV))) : 1
tau_fast = (5*ms)*s_release + (40*ms)*(1-s_release) : second
tau_slow = (5*ms)*s_release + (100*ms)*(1-s_release) : second

# Student-editable properties, one value per neuron.
area : metre**2 (constant)
C : farad (constant)
g_Na : siemens/metre**2 (constant)
g_K_fast : siemens/metre**2 (constant)
g_K_slow : siemens/metre**2 (constant)
g_leak : siemens/metre**2 (constant)
E_Na : volt (constant)
E_K : volt (constant)
E_leak : volt (constant)
tau_q : second (constant)
q_half : volt (constant)
"""

# =============================================================================
# PART 4: RUN ISOLATED CELLS AND THE CONNECTED CIRCUIT
# =============================================================================
if __name__ == "__main__":
    configurations = [ABPD_properties, LP_properties, PY_properties]
    no_connections = np.zeros((3, 3))

    print("Step 1: three isolated minimal neurons...", flush=True)
    isolated, isolated_spikes = simulate_minimal_circuit(
        configurations, no_connections, no_connections, duration,
        equations, conditions,
    )
    print("Step 2: connected inhibitory circuit...", flush=True)
    connected, connected_spikes = simulate_minimal_circuit(
        configurations, fast_connections, slow_connections, duration,
        equations, conditions,
    )

    plot_circuit_results(isolated, "Minimal cells without synaptic connections",
                         conditions, filename="circuit_minimal_isolated.png",
                         save_png=SAVE_PNG, show=False)
    plot_circuit_results(connected, "Minimal pyloric circuit: AB/PD, LP, PY",
                         conditions, filename="circuit_minimal_connected.png",
                         save_png=SAVE_PNG)
    for i, name in enumerate(CELL_NAMES):
        print(f"{name}: isolated {isolated_spikes.count[i]/(duration/second):.1f} Hz, "
              f"connected {connected_spikes.count[i]/(duration/second):.1f} Hz")
    describe_rhythm(connected_spikes)
