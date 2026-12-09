"""A first Brian2 simulation: one spontaneously firing Hodgkin--Huxley cell.

The cell has two voltage-dependent conductances (sodium and potassium) and a
passive leak conductance.  The leak reversal potential is deliberately set to
-30 mV, so the leak depolarises a cell starting near -65 mV and drives regular
spiking without a separate injected current.
"""

# =============================================================================
# PART 1: IMPORTS AND IMPORTANT SETTINGS
# =============================================================================

import sys
from pathlib import Path

from brian2 import Hz, cm, mV, ms, msiemens, second, ufarad

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from brian2_wrapper_tools import plot_basic_results, simulate_basic_cell

conditions = {
    "TIME_STEP": 0.05 * ms,
    "INITIAL_VOLTAGE": -65 * mV,
    "FIRING_THRESHOLD": -55 * mV,
    "FIGURE_FILE": "single_cell_spontaneous_spiking.png",
}
SAVE_PNG = False


# =============================================================================
# PART 2: STUDENT SETTINGS AND EXECUTION
# =============================================================================

# These are the three inputs students can edit and explore.

# 1. How long should the simulation run?
duration = 1 * second

# 2. What electrical properties should the cell have?
# Try changing g_Na, g_K, or g_L and observe the spike shape and firing rate.
# E_L is more positive than the initial voltage, so the leak is depolarising.
cell_properties = {
    "C_m": 1 * ufarad / cm**2,
    "g_Na": 120 * msiemens / cm**2,
    "g_K": 7 * msiemens / cm**2,
    "g_L": 0.5 * msiemens / cm**2,
    "E_Na": 50 * mV,
    "E_K": -77 * mV,
    "E_L": -30 * mV,
}

# 3. Which equations describe the cell?
# Currents use g*(E-v), so a positive current depolarises the membrane.
# exprel avoids a numerical 0/0 in the alpha_m and alpha_n rate equations.
equations = """
dv/dt = (g_Na*m**3*h*(E_Na-v)
         + g_K*n**4*(E_K-v)
         + g_L*(E_L-v))/C_m : volt

dm/dt = alpha_m*(1-m) - beta_m*m : 1
dh/dt = alpha_h*(1-h) - beta_h*h : 1
dn/dt = alpha_n*(1-n) - beta_n*n : 1

alpha_m = 1/ms/exprel(-(v+40*mV)/(10*mV)) : Hz
beta_m  = 4/ms*exp(-(v+65*mV)/(18*mV)) : Hz
alpha_h = 0.07/ms*exp(-(v+65*mV)/(20*mV)) : Hz
beta_h  = 1/ms/(1+exp(-(v+35*mV)/(10*mV))) : Hz
alpha_n = 0.1/ms/exprel(-(v+55*mV)/(10*mV)) : Hz
beta_n  = 0.125/ms*exp(-(v+65*mV)/(80*mV)) : Hz
"""





voltage, spikes = simulate_basic_cell(duration, cell_properties, equations, conditions)
print(f"Detected {spikes.num_spikes} spikes in {duration / second:.1f} s")
print(f"Mean firing rate: {spikes.num_spikes / duration / Hz:.1f} Hz")
plot_basic_results(voltage, spikes, duration, conditions, save_png=SAVE_PNG)
