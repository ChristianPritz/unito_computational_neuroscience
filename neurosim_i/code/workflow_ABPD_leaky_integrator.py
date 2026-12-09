"""Adaptive leaky AB/PD teaching model with spontaneous activity and LP inhibition.

The depolarising leak drives regular spikes without injected current. Each
spike adds a slow outward adaptation current, reducing the firing rate.
LP input transiently suppresses this activity. A leaky integrate-and-fire model
uses a threshold and reset, so it does not reproduce the action-potential shape
or intrinsic bursting of workflow_ABPD_simple.py.
"""

# =============================================================================
# PART 1: IMPORTS AND IMPORTANT SETTINGS
# =============================================================================
import sys
from pathlib import Path
from brian2 import Hz, mV, ms, nA, nF, nS, second
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from brian2_wrapper_tools import plot_leaky_abpd_results, simulate_leaky_abpd

conditions = {
    "TIME_STEP": 0.05 * ms,
    "INITIAL_VOLTAGE": -60 * mV,
    "FIRING_THRESHOLD": -45 * mV,
    "FIGURE_FILE": "ABPD_leaky_integrator_transient_LP_inhibition.png",
}
SAVE_PNG = False

# =============================================================================
# PART 2: STUDENT SETTINGS AND EXECUTION
# =============================================================================
duration = 3 * second
synaptic_event = {
    "onset": 0.5 * second,
    "duration": 0.5 * second,
}

# The depolarising leak supplies the pacemaker drive. The slow adaptation
# current builds with each spike and then decays while the cell is quiet.
cell_properties = {
    "C": 0.628 * nF,
    "g_leak": 25 * nS,
    "E_leak": -30 * mV,
    "reset_voltage": -60 * mV,
    "refractory_period": 2 * ms,
    "tau_w": 200 * ms,
    "adaptation_jump": 0.18 * nA,
    "g_syn": 30 * nS,
    "E_syn": -70 * mV,
    "V_LP_rest": -60 * mV,
    "V_LP_active": 20 * mV,
}

equations = """
# The membrane integrates leak drive, adaptation, and LP inhibition.
dv/dt = (g_leak*(E_leak-v) - w + g_syn*s*(E_syn-v))/C : volt (unless refractory)
dw/dt = -w/tau_w : amp

# LP synapse: quick activation and slower decay after the event.
ds/dt = (s_inf-s)/tau_syn : 1
s_inf = 1/(1+exp((-35*mV-v_LP)/(5*mV))) : 1
tau_syn = (5*ms)*s_inf + (40*ms)*(1-s_inf) : second
dv_LP/dt = 0*volt/second : volt
"""

voltage, spikes = simulate_leaky_abpd(
    duration, cell_properties, equations, synaptic_event, conditions
)
print(f"Detected {spikes.num_spikes} spikes in {duration / second:.1f} recorded s")
print(f"Mean spike rate: {spikes.num_spikes / duration / Hz:.1f} Hz")
plot_leaky_abpd_results(voltage, spikes, duration, synaptic_event, conditions,
                        save_png=SAVE_PNG)
