"""A four-current, intrinsically bursting AB/PD teaching model.

The membrane equation contains only Na, K, leak, and synaptic currents.
Fast Na/K gates make action potentials; one slow K gate (q) accumulates during
activity and recovers during silence, making bursts without an injected current
or an imposed burst schedule. The optional LP input perturbs the rhythm.

This is a qualitative reduction inspired by the bursting AB/PD pacemaker in
Prinz, Bucher & Marder (2004), *Similar network activity from disparate circuit
parameters*. Its parameters and four-current reduction are not from that paper.
"""

# =============================================================================
# PART 1: IMPORTS AND IMPORTANT SETTINGS
# =============================================================================
import sys
from pathlib import Path

from brian2 import Hz, cm, mV, ms, msiemens, nF, nS, second

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from brian2_wrapper_tools import plot_minimal_abpd_results, simulate_minimal_abpd

conditions = {
    "TIME_STEP": 0.05 * ms,
    "INITIAL_VOLTAGE": -55 * mV,
    "FIRING_THRESHOLD": -20 * mV,  # measurement only; no voltage reset
    "FIGURE_FILE": "ABPD_minimal_bursting.png",
}
SAVE_PNG = False

# =============================================================================
# PART 2: STUDENT SETTINGS AND EXECUTION
# =============================================================================
duration = 6 * second
synaptic_event = {
    "onset": 2.6 * second,
    "duration": 0.5 * second,
}

# All intrinsic conductances are densities. The fast and slow K gates contribute
# to the same potassium current; their different speeds create bursting.
cell_properties = {
    "area": 0.628e-3 * cm**2,
    "C": 0.628 * nF,
    "g_Na": 120 * msiemens / cm**2,
    "g_K_fast": 7 * msiemens / cm**2,
    "g_K_slow": 8 * msiemens / cm**2,
    "g_leak": 0.5 * msiemens / cm**2,
    "E_Na": 50 * mV,
    "E_K": -77 * mV,
    "E_leak": -40 * mV,
    "tau_q": 6 * second,
    "g_syn": 100 * nS,
    "E_syn": -70 * mV,
    "V_LP_rest": -60 * mV,
    "V_LP_active": 20 * mV,
}

equations = """
# Four membrane currents. Positive current depolarises the membrane.
dv/dt = (I_Na + I_K + I_leak + I_syn)/C : volt
I_Na = g_Na*m**3*h*(E_Na-v)*area : amp
I_K = (g_K_fast*n**4 + g_K_slow*q)*(E_K-v)*area : amp
I_leak = g_leak*(E_leak-v)*area : amp
I_syn = g_syn*s*(E_syn-v) : amp

# Fast Hodgkin-Huxley gates make and terminate individual spikes.
dm/dt = alpha_m*(1-m) - beta_m*m : 1
dh/dt = alpha_h*(1-h) - beta_h*h : 1
dn/dt = alpha_n*(1-n) - beta_n*n : 1
alpha_m = 1/ms/exprel(-(v+40*mV)/(10*mV)) : Hz
beta_m  = 4/ms*exp(-(v+65*mV)/(18*mV)) : Hz
alpha_h = 0.07/ms*exp(-(v+65*mV)/(20*mV)) : Hz
beta_h  = 1/ms/(1+exp(-(v+35*mV)/(10*mV))) : Hz
alpha_n = 0.1/ms/exprel(-(v+55*mV)/(10*mV)) : Hz
beta_n  = 0.125/ms*exp(-(v+65*mV)/(80*mV)) : Hz

# A single slow K gate creates the burst/pause cycle.
dq/dt = (q_inf-q)/tau_q : 1
q_inf = 1/(1+exp(-(v+45*mV)/(5*mV))) : 1

# Graded LP inhibition; at rest s is near zero. Set g_syn=0*nS to isolate
# the intrinsic burster while retaining the four-current equation.
ds/dt = (s_inf-s)/tau_syn : 1
s_inf = 1/(1+exp((-35*mV-v_LP)/(5*mV))) : 1
tau_syn = (5*ms)*s_inf + (40*ms)*(1-s_inf) : second
dv_LP/dt = 0*volt/second : volt
"""

voltage, spikes = simulate_minimal_abpd(
    duration, cell_properties, equations, synaptic_event, conditions
)
print(f"Detected {spikes.num_spikes} spikes in {duration / second:.1f} recorded s")
print(f"Mean spike rate: {spikes.num_spikes / duration / Hz:.1f} Hz")
plot_minimal_abpd_results(voltage, spikes, duration, synaptic_event, conditions,
                          save_png=SAVE_PNG)
