"""Three-cell pyloric circuit using the eight-current Prinz et al. model.

AB/PD, LP and PY use the published Table 2 sets AB/PD 3, LP 4 and PY 2.
Intrinsic parameters are fixed; only synaptic conductances vary in the sweep.
"""

import numpy as np
from scipy.signal import find_peaks
from brian2 import (
    Clock, Network, NeuronGroup, StateMonitor, Synapses, start_scope, prefs,
    cm, mV, ms, second, msiemens, nF, nS, uM, nA, mM,
)

prefs.codegen.target = "numpy"  # Fast startup in Spyder, Jupyter and joblib workers.

CELL_NAMES = ("AB/PD", "LP", "PY")
FAST_BASELINE = np.array([[0, 7, 1], [1, 0, 0.1], [0, 20, 0]], dtype=float)
SLOW_BASELINE = np.array([[0, 1, 10], [0, 0, 0], [0, 0, 0]], dtype=float)
FAST_EDGES = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 1))
SLOW_EDGES = ((0, 1), (0, 2))

# Table 2, Prinz, Bucher & Marder (2004); densities in mS/cm².
# Columns are AB/PD 3, LP 4, PY 2.
INTRINSIC = {
    "area": 0.628e-3 * cm**2,
    "C": 0.628 * nF,
    "g_Na": np.array([200, 100, 200]) * msiemens / cm**2,
    "g_CaT": np.array([2.5, 0, 7.5]) * msiemens / cm**2,
    "g_CaS": np.array([4, 4, 0]) * msiemens / cm**2,
    "g_A": np.array([50, 20, 50]) * msiemens / cm**2,
    "g_KCa": np.array([5, 0, 0]) * msiemens / cm**2,
    "g_Kd": np.array([50, 25, 75]) * msiemens / cm**2,
    "g_H": np.array([0.01, 0.05, 0.05]) * msiemens / cm**2,
    "g_leak": np.array([0, 0.03, 0]) * msiemens / cm**2,
}

EQUATIONS = """
# Currents use the outward-positive convention; the membrane equation negates them.
dv/dt = (-I_Na-I_CaT-I_CaS-I_A-I_KCa-I_Kd-I_H-I_leak-I_syn)/C : volt

I_Na   = g_Na*m_Na**3*h_Na*(v-E_Na)*area : amp
I_CaT  = g_CaT*m_CaT**3*h_CaT*(v-E_Ca)*area : amp
I_CaS  = g_CaS*m_CaS**3*h_CaS*(v-E_Ca)*area : amp
I_A    = g_A*m_A**3*h_A*(v-E_K)*area : amp
I_KCa  = g_KCa*m_KCa**4*(v-E_K)*area : amp
I_Kd   = g_Kd*m_Kd**4*(v-E_K)*area : amp
I_H    = g_H*m_H*(v-E_H)*area : amp
I_leak = g_leak*(v-E_leak)*area : amp
I_syn  = g_fast*(v-(-70*mV)) + g_slow*(v-(-80*mV)) : amp
g_fast : siemens
g_slow : siemens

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

# Graded inhibitory release; fast glutamatergic and slow cholinergic.
# For each type, the paper uses tau_s = (1-s_inf)/k_minus.
ds_fast/dt = (s_fast_inf-s_fast)/tau_fast : 1
s_fast_inf = 1/(1+exp((-35*mV-v)/(5*mV))) : 1
tau_fast = (1-s_fast_inf)*40*ms : second
ds_slow/dt = (s_slow_inf-s_slow)/tau_slow : 1
s_slow_inf = s_fast_inf : 1
tau_slow = (1-s_slow_inf)*100*ms : second

area : metre**2 (constant)
C : farad (constant)
g_Na : siemens/metre**2 (constant)
g_CaT : siemens/metre**2 (constant)
g_CaS : siemens/metre**2 (constant)
g_A : siemens/metre**2 (constant)
g_KCa : siemens/metre**2 (constant)
g_Kd : siemens/metre**2 (constant)
g_H : siemens/metre**2 (constant)
g_leak : siemens/metre**2 (constant)
"""


def _validate_matrix(matrix, name):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"{name} must be a finite, nonnegative 3x3 matrix")
    if np.any(np.diag(matrix) != 0):
        raise ValueError(f"{name} cannot contain self-connections")
    return matrix


def simulate_circuit(fast=FAST_BASELINE, slow=SLOW_BASELINE,
                     duration_s=7.0, dt_ms=0.1, spike_threshold_mV=-20.0):
    """Run one circuit; return voltage traces and detected spike times.

    Matrices are indexed [source, target] and hold maximal conductance in nS.
    A fresh Brian scope makes repeated calls and separate joblib workers safe.
    """
    fast = _validate_matrix(fast, "fast")
    slow = _validate_matrix(slow, "slow")
    if duration_s <= 0 or dt_ms <= 0:
        raise ValueError("duration_s and dt_ms must be positive")
    start_scope()
    clock = Clock(dt=dt_ms * ms)
    cells = NeuronGroup(3, EQUATIONS, method="exponential_euler", clock=clock,
                        namespace={"E_Na": 50*mV, "E_K": -80*mV,
                                   "E_H": -20*mV, "E_leak": -50*mV,
                                   "Ca_out": 3*mM, "Ca_0": 0.05*uM,
                                   "tau_Ca": 200*ms, "f_Ca": 14.96*uM/nA,
                                   "nernst_factor": 12.2*mV})
    for name, value in INTRINSIC.items():
        setattr(cells, name, value)
    cells.v = -50 * mV
    cells.Ca = 0.05 * uM
    for gate in ("m_Na", "h_Na", "m_CaT", "h_CaT", "m_CaS", "h_CaS",
                 "m_A", "h_A", "m_KCa", "m_Kd", "m_H"):
        setattr(cells, gate, f"{gate}_inf")
    cells.s_fast = 0
    cells.s_slow = 0

    fast_syn = Synapses(cells, cells,
                        "w : siemens\ng_fast_post = w*s_fast_pre : siemens (summed)",
                        clock=clock)
    slow_syn = Synapses(cells, cells,
                        "w : siemens\ng_slow_post = w*s_slow_pre : siemens (summed)",
                        clock=clock)
    for syn, matrix in ((fast_syn, fast), (slow_syn, slow)):
        source, target = np.nonzero(matrix)
        if len(source):
            syn.connect(i=source, j=target)
            syn.w = matrix[source, target] * nS

    monitor = StateMonitor(cells, "v", record=True, clock=clock)
    Network(cells, fast_syn, slow_syn, monitor).run(duration_s * second)
    times_s = np.asarray(monitor.t / second)
    voltage_mV = np.asarray(monitor.v / mV)
    distance = max(1, round(3.0 / dt_ms))
    spikes = []
    for trace in voltage_mV:
        peaks, _ = find_peaks(trace, height=spike_threshold_mV,
                              prominence=8.0, distance=distance)
        spikes.append(times_s[peaks])
    return {"time_s": times_s, "voltage_mV": voltage_mV,
            "spikes_s": tuple(spikes), "fast_nS": fast.copy(), "slow_nS": slow.copy()}
