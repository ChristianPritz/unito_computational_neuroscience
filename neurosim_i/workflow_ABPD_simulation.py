"""Brian2 tutorial: one lobster STG AB/PD pacemaker with LP inhibition.

The intrinsic model follows Prinz, Bucher & Marder (2004), using their AB/PD
model #3 conductance set.  It contains eight membrane currents and intracellular
calcium dynamics.  A transient LP-like glutamatergic synapse inhibits the cell.
"""

# =============================================================================
# PART 1: IMPORTS AND IMPORTANT SETTINGS
# =============================================================================

import sys
from pathlib import Path

from brian2 import Hz, cm, mM, mV, ms, msiemens, nA, nF, nS, second, uM

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from brian2_wrapper_tools import plot_abpd_results, simulate_abpd

conditions = {
    "TIME_STEP": 0.025 * ms,  # approximate original-model time step
    "INITIAL_VOLTAGE": -50 * mV,
    "INITIAL_CALCIUM": 0.05 * uM,
    "FIRING_THRESHOLD": -20 * mV,
    "FIGURE_FILE": "ABPD_transient_LP_inhibition.png",
}
SAVE_PNG = False


# =============================================================================
# PART 2: STUDENT SETTINGS AND EXECUTION
# =============================================================================

duration = 5 * second

# Change these two values to move or lengthen the LP inhibitory input.
synaptic_event = {
    "onset": 1.4 * second,
    "duration": 0.6 * second,
}

# AB/PD model #3 from Table 2 of Prinz, Bucher & Marder (2004).
# Intrinsic conductances are densities; g_syn is a whole-synapse conductance.
cell_properties = {
    "area": 0.628e-3 * cm**2,
    "C": 0.628 * nF,
    "g_Na": 200 * msiemens / cm**2,
    "g_CaT": 2.5 * msiemens / cm**2,
    "g_CaS": 4 * msiemens / cm**2,
    "g_A": 50 * msiemens / cm**2,
    "g_KCa": 5 * msiemens / cm**2,
    "g_Kd": 50 * msiemens / cm**2,
    "g_H": 0.01 * msiemens / cm**2,
    "g_leak": 0 * msiemens / cm**2,
    "E_Na": 50 * mV,
    "E_K": -80 * mV,
    "E_H": -20 * mV,
    "E_leak": -50 * mV,
    "Ca_out": 3 * mM,
    "Ca_0": 0.05 * uM,
    "tau_Ca": 200 * ms,
    "f_Ca": 14.96 * uM / nA,
    "nernst_factor": 12.2 * mV,
    # LP is glutamatergic. The paper tested g_syn = 0, 3, 10, 30, 100 nS.
    "g_syn": 30 * nS,
    "E_syn": -70 * mV,
    "k_minus": 1 / (40 * ms),
    "V_syn_half": -35 * mV,
    "V_syn_slope": 5 * mV,
    "V_pre_rest": -60 * mV,
    "V_pre_active": 20 * mV,
}

equations = """
# Membrane currents (positive terms below are inward/depolarising)
dv/dt = (-I_Na-I_CaT-I_CaS-I_A-I_KCa-I_Kd-I_H-I_leak-I_syn)/C : volt

I_Na   = g_Na*m_Na**3*h_Na*(v-E_Na)*area : amp
I_CaT  = g_CaT*m_CaT**3*h_CaT*(v-E_Ca)*area : amp
I_CaS  = g_CaS*m_CaS**3*h_CaS*(v-E_Ca)*area : amp
I_A    = g_A*m_A**3*h_A*(v-E_K)*area : amp
I_KCa  = g_KCa*m_KCa**4*(v-E_K)*area : amp
I_Kd   = g_Kd*m_Kd**4*(v-E_K)*area : amp
I_H    = g_H*m_H*(v-E_H)*area : amp
I_leak = g_leak*(v-E_leak)*area : amp
I_syn  = g_syn*s*(v-E_syn) : amp

# Calcium concentration and calcium reversal potential
dCa/dt = (-f_Ca*(I_CaT+I_CaS)-Ca+Ca_0)/tau_Ca : mole/metre**3
E_Ca = nernst_factor*log(Ca_out/Ca) : volt

# Fast sodium current
dm_Na/dt = (m_Na_inf-m_Na)/tau_m_Na : 1
dh_Na/dt = (h_Na_inf-h_Na)/tau_h_Na : 1
m_Na_inf = 1/(1+exp((v/mV+25.5)/-5.29)) : 1
h_Na_inf = 1/(1+exp((v/mV+48.9)/5.18)) : 1
tau_m_Na = (-2.52/(1+exp((v/mV+120)/-25))+2.64)*ms : second
tau_h_Na = (1.34/(1+exp(-(v/mV+62.9)/10)))*(1/(1+exp((v/mV+34.9)/3.6))+1.5)*ms : second

# Transient and slow calcium currents
dm_CaT/dt = (m_CaT_inf-m_CaT)/tau_m_CaT : 1
dh_CaT/dt = (h_CaT_inf-h_CaT)/tau_h_CaT : 1
m_CaT_inf = 1/(1+exp((v/mV+27.1)/-7.2)) : 1
h_CaT_inf = 1/(1+exp((v/mV+32.1)/5.5)) : 1
tau_m_CaT = (-42.6/(1+exp((v/mV+68.1)/-20.5))+43.4)*ms : second
tau_h_CaT = (-179.6/(1+exp((v/mV+55)/-16.9))+210)*ms : second

dm_CaS/dt = (m_CaS_inf-m_CaS)/tau_m_CaS : 1
dh_CaS/dt = (h_CaS_inf-h_CaS)/tau_h_CaS : 1
m_CaS_inf = 1/(1+exp((v/mV+33)/-8.1)) : 1
h_CaS_inf = 1/(1+exp((v/mV+60)/6.2)) : 1
tau_m_CaS = (2.8+14/(exp((v/mV+27)/10)+exp((v/mV+70)/-13)))*ms : second
tau_h_CaS = (120+300/(exp((v/mV+55)/9)+exp((v/mV+65)/-16)))*ms : second

# A-type, calcium-dependent, delayed-rectifier, and H currents
dm_A/dt = (m_A_inf-m_A)/tau_m_A : 1
dh_A/dt = (h_A_inf-h_A)/tau_h_A : 1
m_A_inf = 1/(1+exp((v/mV+27.2)/-8.7)) : 1
h_A_inf = 1/(1+exp((v/mV+56.9)/4.9)) : 1
tau_m_A = (-20.8/(1+exp((v/mV+32.9)/-15.2))+23.2)*ms : second
tau_h_A = (-58.4/(1+exp((v/mV+38.9)/-26.5))+77.2)*ms : second

dm_KCa/dt = (m_KCa_inf-m_KCa)/tau_m_KCa : 1
m_KCa_inf = (Ca/(Ca+3*uM))/(1+exp((v/mV+28.3)/-12.6)) : 1
tau_m_KCa = (-150.2/(1+exp((v/mV+46)/-22.7))+180.6)*ms : second

dm_Kd/dt = (m_Kd_inf-m_Kd)/tau_m_Kd : 1
m_Kd_inf = 1/(1+exp((v/mV+12.3)/-11.8)) : 1
tau_m_Kd = (-12.8/(1+exp((v/mV+28.3)/-19.2))+14.4)*ms : second

dm_H/dt = (m_H_inf-m_H)/tau_m_H : 1
m_H_inf = 1/(1+exp((v/mV+75)/5.5)) : 1
tau_m_H = 2*ms/(exp((v/mV+169.7)/-11.6)+exp((v/mV-26.7)/14.3)) : second

# Graded LP glutamatergic synapse from the paper
ds/dt = (s_inf-s)/tau_s : 1
s_inf = 1/(1+exp((V_syn_half-v_LP)/V_syn_slope)) : 1
tau_s = (1-s_inf)/k_minus : second
dv_LP/dt = 0*volt/second : volt
"""

voltage, spikes = simulate_abpd(
    duration, cell_properties, equations, synaptic_event, conditions
)
print(f"Detected {spikes.num_spikes} spikes in {duration / second:.1f} recorded s")
print(f"Mean spike rate: {spikes.num_spikes / duration / Hz:.1f} Hz")
plot_abpd_results(voltage, spikes, duration, synaptic_event, conditions,
                  save_png=SAVE_PNG)
