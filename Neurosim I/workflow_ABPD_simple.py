"""Simplified lobster STG AB/PD model with transient LP inhibition.

This student version preserves the core AB/PD pacemaker principle but uses a
reduced set of currents and simplified kinetics. Fast inward current generates
spikes, slow calcium sustains each burst, and potassium currents terminate it.
It is a teaching model, not an exact reproduction of the paper.
"""

# =============================================================================
# PART 1: IMPORTS AND IMPORTANT SETTINGS
# =============================================================================
import sys
from pathlib import Path
from brian2 import Hz, cm, mV, ms, msiemens, nF, nS, second, uM
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from brian2_wrapper_tools import plot_simple_results, simulate_cell_simple

conditions = {}
conditions["TIME_STEP"] = 0.05 * ms
conditions["INITIAL_VOLTAGE"] = -50 * mV
conditions["INITIAL_CALCIUM"] = 0.05 * uM
conditions["FIRING_THRESHOLD"] = -20 * mV
conditions["FIGURE_FILE"] = "ABPD_simple_transient_LP_inhibition.png"
conditions["duration"] = 3 * second
SAVE_PNG = False

synaptic_event = {
    "onset": 0.5 * second,
    "duration": 0.5 * second,
}

# Reduced conductance set inspired by paper AB/PD model #3. CaT and A currents
# are omitted: their roles are absorbed into the slow Ca and K currents.
cell_properties = {
    "area": 0.628e-3 * cm**2,
    "C": 0.628 * nF,
    "g_Na": 250 * msiemens / cm**2,
    # A stronger slow Ca current sustains a longer train within each burst.
    "g_CaS": 8 * msiemens / cm**2,
    # K(Ca) terminates each burst; Kd repolarises the individual spikes.
    "g_KCa": 20 * msiemens / cm**2,
    "g_Kd": 35 * msiemens / cm**2,
    "g_H": 0.02 * msiemens / cm**2,
    "g_leak": 0 * msiemens / cm**2,
    "g_syn": 30 * nS,
    "E_syn": -70 * mV,
    "V_LP_rest": -60 * mV,
    "V_LP_active": 20 * mV,
}

# Each current still has the familiar form g * gates * (E - v).
# Compared with the detailed model, activation gates marked "inf" respond
# instantly and all dynamic gates use a constant, easy-to-read time constant.
equations = """
dv/dt = (I_Na+I_CaS+I_KCa+I_Kd+I_H+I_leak+I_syn)/C : volt

I_Na   = g_Na*m_Na_inf**3*h_Na*(50*mV-v)*area : amp
I_CaS  = g_CaS*m_CaS**3*h_CaS*(E_Ca-v)*area : amp
I_KCa  = g_KCa*m_KCa**4*(-80*mV-v)*area : amp
I_Kd   = g_Kd*m_Kd**4*(-80*mV-v)*area : amp
I_H    = g_H*m_H*(-20*mV-v)*area : amp
I_leak = g_leak*(-50*mV-v)*area : amp
I_syn  = g_syn*s*(E_syn-v) : amp

# Simple calcium handling and a calcium-dependent reversal potential
dCa/dt = (14.96*uM/nA*I_CaS-Ca+0.05*uM)/(250*ms) : mole/metre**3
E_Ca = 12.2*mV*log(3*mM/Ca) : volt

# Instantaneous activation curves for the fast currents
m_Na_inf  = 1/(1+exp(-(v+25.5*mV)/(5.29*mV))) : 1

# Slow gates: one sigmoid target and one fixed time constant per gate
dh_Na/dt = (h_Na_inf-h_Na)/(3*ms) : 1
h_Na_inf = 1/(1+exp((v+48.9*mV)/(5.18*mV))) : 1

dm_CaS/dt = (m_CaS_inf-m_CaS)/(20*ms) : 1
m_CaS_inf = 1/(1+exp(-(v+33*mV)/(8.1*mV))) : 1
dh_CaS/dt = (h_CaS_inf-h_CaS)/(300*ms) : 1
h_CaS_inf = 1/(1+exp((v+60*mV)/(6.2*mV))) : 1

# Slow calcium-dependent potassium feedback terminates each burst.
dm_KCa/dt = (m_KCa_inf-m_KCa)/(120*ms) : 1
m_KCa_inf = (Ca/(Ca+3*uM))/(1+exp(-(v+28.3*mV)/(12.6*mV))) : 1

dm_Kd/dt = (m_Kd_inf-m_Kd)/(15*ms) : 1
m_Kd_inf = 1/(1+exp(-(v+12.3*mV)/(11.8*mV))) : 1

dm_H/dt = (m_H_inf-m_H)/(500*ms) : 1
m_H_inf = 1/(1+exp((v+75*mV)/(5.5*mV))) : 1

# Simplified first-order LP synapse: fast onset and slower offset
ds/dt = (s_inf-s)/tau_syn : 1
s_inf = 1/(1+exp((-35*mV-v_LP)/(5*mV))) : 1
tau_syn = (5*ms)*s_inf + (40*ms)*(1-s_inf) : second
dv_LP/dt = 0*volt/second : volt
"""

voltage, spikes = simulate_cell_simple(
    conditions["duration"], cell_properties, equations, synaptic_event,conditions
)
duration = conditions["duration"]
print(f"Detected {spikes.num_spikes} spikes in {duration / second:.1f} recorded s")
print(f"Mean spike rate: {spikes.num_spikes / duration / Hz:.1f} Hz")
plot_simple_results(voltage, spikes, conditions["duration"], synaptic_event,
                    conditions, save_png=SAVE_PNG)
