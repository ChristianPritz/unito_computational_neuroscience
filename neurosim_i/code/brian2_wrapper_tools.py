"""Brian2 construction, simulation, and plotting helpers for the student workflows.

The workflows keep the editable equations and parameters; this module handles
the repeated Brian2 setup and figure formatting.
"""

import matplotlib.pyplot as plt
import numpy as np
from brian2 import (
    Hz, Network, NeuronGroup, SpikeMonitor, StateMonitor, Synapses,
    defaultclock, mV, ms, nS, prefs, run, second, start_scope, uM,
)

prefs.codegen.target = "numpy"

CELL_NAMES = ("AB/PD", "LP", "PY")
COLORS = ("#2457A6", "#D1495B", "#2A9D8F")


def _check_event(duration, synaptic_event):
    onset = synaptic_event["onset"]
    event_duration = synaptic_event["duration"]
    if onset < 0 * second or event_duration < 0 * second or onset + event_duration > duration:
        raise ValueError("The synaptic event must fit within the recorded simulation.")
    return onset, event_duration


def _finish_plot(fig, save_png, filename, show):
    if save_png:
        if not filename:
            raise ValueError("A figure filename is required when save_png=True.")
        fig.savefig(filename, dpi=180)
    if show:
        plt.show()
    return fig


# Simplified AB/PD cell -------------------------------------------------------

def build_cell_simple(cell_properties, equations, conditions):
    """Create the reduced AB/PD cell and initialise its dynamic gates."""
    cell = NeuronGroup(
        1, equations, method="exponential_euler",
        threshold="v > firing_threshold", refractory="v > firing_threshold",
        namespace={**cell_properties, "firing_threshold": conditions["FIRING_THRESHOLD"]},
        name="simple_ABPD_cell",
    )
    cell.v = conditions["INITIAL_VOLTAGE"]
    cell.Ca = conditions["INITIAL_CALCIUM"]
    cell.v_LP = cell_properties["V_LP_rest"]
    cell.s = "s_inf"
    for gate in ("h_Na", "m_CaS", "h_CaS", "m_KCa", "m_Kd", "m_H"):
        setattr(cell, gate, f"{gate}_inf")
    return cell


def simulate_cell_simple(duration, cell_properties, equations, synaptic_event,
                         conditions, settling_time=3 * second):
    """Settle the reduced pacemaker, then record one LP inhibitory event."""
    onset, event_duration = _check_event(duration, synaptic_event)
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cell = build_cell_simple(cell_properties, equations, conditions)
    run(settling_time)
    voltage = StateMonitor(cell, ["v", "s", "Ca"], record=True)
    spikes = SpikeMonitor(cell)
    run(onset)
    cell.v_LP = cell_properties["V_LP_active"]
    run(event_duration)
    cell.v_LP = cell_properties["V_LP_rest"]
    run(duration - onset - event_duration)
    return voltage, spikes


def plot_simple_results(voltage, spikes, duration, synaptic_event, conditions,
                        save_png=False, show=True):
    """Plot reduced AB/PD voltage, LP synapse activation, and calcium."""
    time_s = (voltage.t - voltage.t[0]) / second
    onset_s = synaptic_event["onset"] / second
    end_s = (synaptic_event["onset"] + synaptic_event["duration"]) / second
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]},
                             constrained_layout=True)
    fig.suptitle("Simplified AB/PD pacemaker with transient LP inhibition", fontsize=14)
    axes[0].plot(time_s, voltage.v[0] / mV, color="#2457A6", linewidth=0.9)
    axes[0].axhline(0, color="black", linewidth=1.0, label="0 mV")
    axes[0].axhline(conditions["FIRING_THRESHOLD"] / mV, color="#D62728",
                    linestyle="--", linewidth=1.2, label="Spike-detection threshold")
    axes[0].set(ylabel="Voltage (mV)")
    axes[1].plot(time_s, voltage.s[0], color="#7A5195", linewidth=1.3)
    axes[1].set(ylabel="LP synapse\nactivation, $s$", ylim=(-0.03, 1.03))
    axes[2].plot(time_s, voltage.Ca[0] / uM, color="#2A9D8F", linewidth=1.2)
    axes[2].set(xlabel="Recorded time (s)", ylabel="[Ca²⁺]\n(µM)")
    for axis in axes:
        axis.axvspan(onset_s, end_s, color="#F4A261", alpha=0.25,
                     label="LP inhibitory event")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, ncol=3, fontsize=8)
    return _finish_plot(fig, save_png, conditions.get("FIGURE_FILE"), show)


# Minimal four-current AB/PD cell --------------------------------------------

def build_minimal_abpd_cell(cell_properties, equations, conditions):
    """Initialise the fast Na/K gates and the slow burst-terminating K gate."""
    cell = NeuronGroup(
        1, equations, method="exponential_euler",
        threshold="v > firing_threshold", refractory="v > firing_threshold",
        namespace={**cell_properties, "firing_threshold": conditions["FIRING_THRESHOLD"]},
        name="minimal_ABPD_cell",
    )
    cell.v = conditions["INITIAL_VOLTAGE"]
    for gate in ("m", "h", "n"):
        setattr(cell, gate, f"alpha_{gate}/(alpha_{gate} + beta_{gate})")
    cell.q = "q_inf"
    cell.v_LP = cell_properties["V_LP_rest"]
    cell.s = "s_inf"
    return cell


def simulate_minimal_abpd(duration, cell_properties, equations, synaptic_event,
                          conditions, settling_time=5 * second):
    """Settle the autonomous burster, then record an optional LP event."""
    onset, event_duration = _check_event(duration, synaptic_event)
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cell = build_minimal_abpd_cell(cell_properties, equations, conditions)
    run(settling_time)
    voltage = StateMonitor(cell, ["v", "q", "s"], record=True)
    spikes = SpikeMonitor(cell)
    run(onset)
    cell.v_LP = cell_properties["V_LP_active"]
    run(event_duration)
    cell.v_LP = cell_properties["V_LP_rest"]
    run(duration - onset - event_duration)
    return voltage, spikes


def plot_minimal_abpd_results(voltage, spikes, duration, synaptic_event,
                              conditions, save_png=False, show=True):
    """Show voltage bursts, slow potassium feedback, and LP activation."""
    time_s = (voltage.t - voltage.t[0]) / second
    onset_s = synaptic_event["onset"] / second
    end_s = (synaptic_event["onset"] + synaptic_event["duration"]) / second
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]},
                             constrained_layout=True)
    fig.suptitle("Minimal AB/PD burster: Na, K, leak, and synapse", fontsize=14)
    axes[0].plot(time_s, voltage.v[0] / mV, color="#2457A6", linewidth=0.8)
    axes[0].axhline(conditions["FIRING_THRESHOLD"] / mV, color="#D62728",
                    linestyle="--", linewidth=1, label="Spike-detection threshold")
    axes[0].set(ylabel="Voltage (mV)")
    axes[1].plot(time_s, voltage.q[0], color="#2A9D8F", linewidth=1.2)
    axes[1].set(ylabel="Slow K gate, $q$")
    axes[2].plot(time_s, voltage.s[0], color="#7A5195", linewidth=1.2)
    axes[2].set(xlabel="Recorded time (s)", ylabel="LP synapse\nactivation, $s$",
                ylim=(-0.03, 1.03))
    for axis in axes:
        axis.axvspan(onset_s, end_s, color="#F4A261", alpha=0.25,
                     label="LP inhibitory event")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    return _finish_plot(fig, save_png, conditions.get("FIGURE_FILE"), show)


# Hodgkin--Huxley introductory cell ------------------------------------------

def build_basic_cell(cell_properties, equations, conditions):
    """Create one Hodgkin--Huxley cell and initialise its gates."""
    cell = NeuronGroup(
        1, equations, method="exponential_euler",
        threshold="v > firing_threshold", refractory="v > firing_threshold",
        namespace={**cell_properties, "firing_threshold": conditions["FIRING_THRESHOLD"]},
        name="single_hh_cell",
    )
    cell.v = conditions["INITIAL_VOLTAGE"]
    cell.m = "alpha_m/(alpha_m + beta_m)"
    cell.h = "alpha_h/(alpha_h + beta_h)"
    cell.n = "alpha_n/(alpha_n + beta_n)"
    return cell


def simulate_basic_cell(duration, cell_properties, equations, conditions):
    """Run the introductory cell for the requested duration."""
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cell = build_basic_cell(cell_properties, equations, conditions)
    voltage = StateMonitor(cell, "v", record=True)
    spikes = SpikeMonitor(cell)
    run(duration)
    return voltage, spikes


def plot_basic_results(voltage, spikes, duration, conditions,
                       save_png=False, show=True):
    """Plot the complete trace and a zoom of the last 250 ms."""
    time_ms = voltage.t / ms
    voltage_mv = voltage.v[0] / mV
    firing_rate = spikes.num_spikes / duration
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)
    fig.suptitle(f"Spontaneous activity of one conductance-based neuron "
                 f"({firing_rate / Hz:.1f} Hz)", fontsize=14)
    axes[0].plot(time_ms, voltage_mv, color="#2457A6", linewidth=0.8)
    axes[0].set(title="Complete simulation", ylabel="Membrane voltage (mV)")
    zoom_start = max(0.0, (duration - 250 * ms) / ms)
    axes[1].plot(time_ms, voltage_mv, color="#D1495B", linewidth=1.2)
    axes[1].set(title="Final 250 ms (zoom)", xlabel="Time (ms)",
                ylabel="Membrane voltage (mV)", xlim=(zoom_start, duration / ms))
    for axis in axes:
        axis.axhline(0, color="black", linewidth=1.0, label="0 mV")
        axis.axhline(conditions["FIRING_THRESHOLD"] / mV, color="#D62728",
                     linestyle="--", linewidth=1.2, label="Firing threshold")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper right", frameon=False)
    return _finish_plot(fig, save_png, conditions.get("FIGURE_FILE"), show)


# Detailed AB/PD cell ---------------------------------------------------------

def build_abpd_cell(cell_properties, equations, conditions):
    """Create the detailed AB/PD cell and initialise its gates."""
    cell = NeuronGroup(
        1, equations, method="exponential_euler",
        threshold="v > firing_threshold", refractory="v > firing_threshold",
        namespace={**cell_properties, "firing_threshold": conditions["FIRING_THRESHOLD"]},
        name="ABPD_cell",
    )
    cell.v = conditions["INITIAL_VOLTAGE"]
    cell.Ca = conditions["INITIAL_CALCIUM"]
    cell.v_LP = cell_properties["V_pre_rest"]
    cell.s = "s_inf"
    for gate in ("m_Na", "h_Na", "m_CaT", "h_CaT", "m_CaS", "h_CaS",
                 "m_A", "h_A", "m_KCa", "m_Kd", "m_H"):
        setattr(cell, gate, f"{gate}_inf")
    return cell


def simulate_abpd(duration, cell_properties, equations, synaptic_event,
                  conditions, settling_time=5 * second):
    """Settle the detailed AB/PD pacemaker and deliver one timed LP input."""
    onset, event_duration = _check_event(duration, synaptic_event)
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cell = build_abpd_cell(cell_properties, equations, conditions)
    run(settling_time)
    voltage = StateMonitor(cell, ["v", "s", "Ca"], record=True)
    spikes = SpikeMonitor(cell)
    run(onset)
    cell.v_LP = cell_properties["V_pre_active"]
    run(event_duration)
    cell.v_LP = cell_properties["V_pre_rest"]
    run(duration - onset - event_duration)
    return voltage, spikes


def plot_abpd_results(voltage, spikes, duration, synaptic_event, conditions,
                      save_png=False, show=True):
    """Plot detailed AB/PD voltage, LP activation, and calcium."""
    time_s = (voltage.t - voltage.t[0]) / second
    onset_s = synaptic_event["onset"] / second
    end_s = (synaptic_event["onset"] + synaptic_event["duration"]) / second
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]},
                             constrained_layout=True)
    fig.suptitle("Lobster STG AB/PD model receiving transient LP inhibition", fontsize=14)
    axes[0].plot(time_s, voltage.v[0] / mV, color="#2457A6", linewidth=0.9)
    axes[0].axhline(0, color="black", linewidth=1.0, label="0 mV")
    axes[0].axhline(conditions["FIRING_THRESHOLD"] / mV, color="#D62728",
                    linestyle="--", linewidth=1.2, label="Spike-detection threshold")
    axes[0].set(ylabel="Voltage (mV)")
    axes[1].plot(time_s, voltage.s[0], color="#7A5195", linewidth=1.3)
    axes[1].set(ylabel="LP synapse\nactivation, $s$", ylim=(-0.03, 1.03))
    axes[2].plot(time_s, voltage.Ca[0] / uM, color="#2A9D8F", linewidth=1.2)
    axes[2].set(xlabel="Recorded time (s)", ylabel="[Ca²⁺]\n(µM)")
    for axis in axes:
        axis.axvspan(onset_s, end_s, color="#F4A261", alpha=0.25,
                     label="LP inhibitory event")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, ncol=3, fontsize=8)
    return _finish_plot(fig, save_png, conditions.get("FIGURE_FILE"), show)


# Three-cell circuit ----------------------------------------------------------

def build_cells(configurations, equations, conditions):
    """Create cells with shared equations and individual properties."""
    cells = NeuronGroup(
        len(configurations), equations, method="exponential_euler",
        threshold="v > firing_threshold", refractory="v > firing_threshold",
        namespace={"firing_threshold": conditions["FIRING_THRESHOLD"]},
    )
    for index, properties in enumerate(configurations):
        for key, value in properties.items():
            setattr(cells[index:index + 1], key, value)
    cells.v = conditions["INITIAL_VOLTAGE"]
    cells.Ca = conditions["INITIAL_CALCIUM"]
    for gate in ("h_Na", "m_CaS", "h_CaS", "m_KCa", "m_Kd", "m_H", "h_A"):
        setattr(cells, gate, f"{gate}_inf")
    cells.s_fast = 0
    cells.s_slow = 0
    return cells


def connect_cells(cells, matrix, kind):
    """Connect cells; matrix rows are sources and columns are targets, in nS."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (len(cells), len(cells)) or np.any(matrix < 0):
        raise ValueError("Use a non-negative, square connectivity matrix.")
    connections = Synapses(cells, cells, model=f"""
        weight : siemens (constant)
        g_{kind}_post = weight*s_{kind}_pre : siemens (summed)
    """)
    sources, targets = np.nonzero(matrix)
    if len(sources):
        connections.connect(i=sources, j=targets)
        connections.weight = matrix[sources, targets] * nS
    else:
        connections.active = False
    return connections


def simulate_circuit(configurations, fast_matrix, slow_matrix, duration,
                     equations, conditions, settling_time=5 * second):
    """Run isolated cells or a recurrent circuit with the same equations."""
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cells = build_cells(configurations, equations, conditions)
    fast = connect_cells(cells, fast_matrix, "fast")
    slow = connect_cells(cells, slow_matrix, "slow")
    network = Network(cells, fast, slow)
    network.run(settling_time)
    voltage = StateMonitor(cells, "v", record=True)
    spikes = SpikeMonitor(cells)
    network.add(voltage, spikes)
    network.run(duration)
    return voltage, spikes


def describe_rhythm(spikes):
    """Report how many complete AB/PD cycles have the AB/PD, LP, PY order."""
    trains = [np.asarray(spikes.spike_trains()[i] / second) for i in range(3)]
    abpd = trains[0]
    if len(abpd) < 2:
        print("Too few pacemaker spikes to measure a rhythm.")
        return
    starts = abpd[np.r_[True, np.diff(abpd) > 0.1]][1:]
    passed = 0
    periods = np.diff(starts)
    for onset, next_onset in zip(starts[:-1], starts[1:]):
        bursts = [t[(t >= onset) & (t < next_onset)] for t in trains]
        if any(len(t) < 2 for t in bursts):
            continue
        ab, lp, py = bursts
        passed += int(ab[-1] < lp[0] < py[0] and lp[-1] < py[-1])
    if len(periods):
        print(f"Triphasic order: {passed}/{len(periods)} complete cycles; "
              f"mean period {periods.mean():.3f} s")
    else:
        print("Too few complete bursts to measure a cycle period.")


def plot_circuit_results(voltage, title, conditions, filename=None,
                         save_png=False, show=True):
    """Plot aligned voltage traces for the three cells."""
    time = (voltage.t - voltage.t[0]) / second
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             constrained_layout=True)
    fig.suptitle(title, fontsize=14)
    for i, (name, color) in enumerate(zip(CELL_NAMES, COLORS)):
        axes[i].plot(time, voltage.v[i] / mV, color=color, lw=0.8)
        axes[i].axhline(0, color="black", lw=0.7, label="0 mV")
        axes[i].axhline(conditions["FIRING_THRESHOLD"] / mV, color="red",
                        ls="--", lw=0.8, label="Spike detection")
        axes[i].set(ylabel=f"{name}\nVoltage (mV)", ylim=(-85, 60))
        axes[i].grid(alpha=0.15)
        axes[i].spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", fontsize=8, framealpha=0.9)
    axes[-1].set(xlabel="Recorded time (s)", xlim=(0, time[-1]))
    return _finish_plot(fig, save_png, filename, show)


# Three-cell circuit using the minimal Na/K/leak model ------------------------

def build_minimal_circuit_cells(configurations, equations, conditions):
    """Create AB/PD, LP, and PY cells with the same four-current equations."""
    cells = NeuronGroup(
        len(configurations), equations, method="exponential_euler",
        threshold="v > firing_threshold", refractory="v > firing_threshold",
        namespace={"firing_threshold": conditions["FIRING_THRESHOLD"]},
        name="minimal_pyloric_cells",
    )
    for index, properties in enumerate(configurations):
        for key, value in properties.items():
            setattr(cells[index:index + 1], key, value)
    cells.v = conditions["INITIAL_VOLTAGE"]
    for gate in ("m", "h", "n"):
        setattr(cells, gate, f"alpha_{gate}/(alpha_{gate} + beta_{gate})")
    cells.q = "q_inf"
    cells.s_fast = 0
    cells.s_slow = 0
    return cells


def simulate_minimal_circuit(configurations, fast_matrix, slow_matrix, duration,
                             equations, conditions, settling_time=5 * second):
    """Run the minimal cells in isolation or with recurrent inhibition."""
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cells = build_minimal_circuit_cells(configurations, equations, conditions)
    fast = connect_cells(cells, fast_matrix, "fast")
    slow = connect_cells(cells, slow_matrix, "slow")
    network = Network(cells, fast, slow)
    network.run(settling_time)
    voltage = StateMonitor(cells, ["v", "q", "s_fast", "s_slow"], record=True)
    spikes = SpikeMonitor(cells)
    network.add(voltage, spikes)
    network.run(duration)
    return voltage, spikes


# Adaptive leaky integrate-and-fire AB/PD teaching model ----------------------

def build_leaky_abpd_cell(cell_properties, equations, conditions):
    """Create a leaky integrate-and-fire cell with spike-triggered adaptation."""
    cell = NeuronGroup(
        1, equations, method="exponential_euler",
        threshold="v > firing_threshold",
        reset="v = reset_voltage; w += adaptation_jump",
        refractory=cell_properties["refractory_period"],
        namespace={**cell_properties, "firing_threshold": conditions["FIRING_THRESHOLD"]},
        name="leaky_ABPD_cell",
    )
    cell.v = conditions["INITIAL_VOLTAGE"]
    cell.w = 0 * cell_properties["adaptation_jump"]
    cell.v_LP = cell_properties["V_LP_rest"]
    cell.s = "s_inf"
    return cell


def simulate_leaky_abpd(duration, cell_properties, equations, synaptic_event,
                        conditions, settling_time=1 * second):
    """Record spontaneous activity before, during, and after LP inhibition."""
    onset, event_duration = _check_event(duration, synaptic_event)
    start_scope()
    defaultclock.dt = conditions["TIME_STEP"]
    cell = build_leaky_abpd_cell(cell_properties, equations, conditions)
    run(settling_time)
    voltage = StateMonitor(cell, ["v", "s", "w"], record=True)
    spikes = SpikeMonitor(cell)
    run(onset)
    cell.v_LP = cell_properties["V_LP_active"]
    run(event_duration)
    cell.v_LP = cell_properties["V_LP_rest"]
    run(duration - onset - event_duration)
    return voltage, spikes


def plot_leaky_abpd_results(voltage, spikes, duration, synaptic_event, conditions,
                            save_png=False, show=True):
    """Plot leaky-cell voltage, LP activation, and slow adaptation current."""
    from brian2 import nA

    time_s = (voltage.t - voltage.t[0]) / second
    onset_s = synaptic_event["onset"] / second
    end_s = (synaptic_event["onset"] + synaptic_event["duration"]) / second
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1, 1]},
                             constrained_layout=True)
    fig.suptitle("Adaptive leaky AB/PD pacemaker with transient LP inhibition", fontsize=14)
    axes[0].plot(time_s, voltage.v[0] / mV, color="#2457A6", linewidth=0.9)
    axes[0].axhline(conditions["FIRING_THRESHOLD"] / mV, color="#D62728",
                    linestyle="--", linewidth=1.2, label="Spike threshold")
    axes[0].set(ylabel="Voltage (mV)")
    axes[1].plot(time_s, voltage.s[0], color="#7A5195", linewidth=1.3)
    axes[1].set(ylabel="LP synapse\nactivation, $s$", ylim=(-0.03, 1.03))
    axes[2].plot(time_s, voltage.w[0] / nA, color="#2A9D8F", linewidth=1.2)
    axes[2].set(xlabel="Recorded time (s)", ylabel="Adaptation\ncurrent (nA)")
    for axis in axes:
        axis.axvspan(onset_s, end_s, color="#F4A261", alpha=0.25,
                     label="LP inhibitory event")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper right", frameon=False, fontsize=8)
    return _finish_plot(fig, save_png, conditions.get("FIGURE_FILE"), show)
