#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 11:44:59 2026

@author: wormulon
"""
import matplotlib.pyplot as plt
from brian2 import (
    Hz,
    NeuronGroup,
    SpikeMonitor,
    StateMonitor,
    cm,
    defaultclock,
    log,
    mM,
    mV,
    ms,
    msiemens,
    nA,
    nF,
    nS,
    prefs,
    run,
    second,
    start_scope,
    uM,
)


def build_cell_simple(cell_properties, equations,conditions):
    
    INITIAL_VOLTAGE = conditions["INITIAL_VOLTAGE"]
    INITIAL_CALCIUM = conditions["INITIAL_CALCIUM"]
    FIRING_THRESHOLD = conditions["FIRING_THRESHOLD"]
    FIGURE_FILE = conditions["FIGURE_FILE"]


    
    
    """Create the simplified AB/PD cell and initialise its dynamic gates."""

    parameters = {**cell_properties, "firing_threshold": FIRING_THRESHOLD}
    cell = NeuronGroup(
        1,
        equations,
        method="exponential_euler",
        threshold="v > firing_threshold",
        refractory="v > firing_threshold",
        namespace=parameters,
        name="simple_ABPD_cell",
    )

    cell.v = INITIAL_VOLTAGE
    cell.Ca = INITIAL_CALCIUM
    cell.v_LP = cell_properties["V_LP_rest"]
    cell.s = "s_inf"

    # Six channel gates are dynamic in this reduced model.
    for gate in ("h_Na", "m_CaS", "h_CaS", "m_KCa", "m_Kd", "m_H"):
        setattr(cell, gate, f"{gate}_inf")
    return cell


def simulate_cell_simple(duration, cell_properties, equations, synaptic_event,
                  conditions, settling_time=3 * second):
    
    
    
    
    """Settle the cell, record it, and apply one timed LP inhibitory event."""

    #Unpacking the conditions: 
    
    TIME_STEP = conditions["TIME_STEP"]
    FIGURE_FILE = conditions["FIGURE_FILE"]
    

    onset = synaptic_event["onset"]
    event_duration = synaptic_event["duration"]
    event_end = onset + event_duration
    if onset < 0 * second or event_duration < 0 * second or event_end > duration:
        raise ValueError("The synaptic event must fit within the simulation.")

    start_scope()
    defaultclock.dt = TIME_STEP
    cell = build_cell_simple(cell_properties, equations,conditions)

    # Let the slow gates approach the cell's natural rhythm before recording.
    run(settling_time)
    voltage_monitor = StateMonitor(cell, ["v", "s", "Ca"], record=True)
    spike_monitor = SpikeMonitor(cell)

    run(onset)
    cell.v_LP = cell_properties["V_LP_active"]
    run(event_duration)
    cell.v_LP = cell_properties["V_LP_rest"]
    run(duration - event_end)
    return voltage_monitor, spike_monitor


def plot_results(voltage_monitor, spike_monitor, duration, synaptic_event):
    """Plot membrane voltage, synaptic activation, and calcium."""

    time_s = (voltage_monitor.t - voltage_monitor.t[0]) / second
    voltage_mv = voltage_monitor.v[0] / mV
    onset_s = synaptic_event["onset"] / second
    event_end_s = (synaptic_event["onset"] + synaptic_event["duration"]) / second

    fig, axes = plt.subplots(
        3, 1, figsize=(10, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1, 1]}, constrained_layout=True,
    )
    fig.suptitle("Simplified AB/PD pacemaker with transient LP inhibition",
                 fontsize=14)

    axes[0].plot(time_s, voltage_mv, color="#2457A6", linewidth=0.9)
    axes[0].axhline(0, color="black", linewidth=1.0, label="0 mV")
    axes[0].axhline(
        FIRING_THRESHOLD / mV, color="#D62728", linestyle="--", linewidth=1.2,
        label="Spike-detection threshold (−20 mV)",
    )
    axes[0].set(ylabel="Voltage (mV)")

    axes[1].plot(time_s, voltage_monitor.s[0], color="#7A5195", linewidth=1.3)
    axes[1].set(ylabel="LP synapse\nactivation, $s$", ylim=(-0.03, 1.03))

    axes[2].plot(time_s, voltage_monitor.Ca[0] / uM,
                 color="#2A9D8F", linewidth=1.2)
    axes[2].set(xlabel="Recorded time (s)", ylabel="[Ca²⁺]\n(µM)")

    for axis in axes:
        axis.axvspan(onset_s, event_end_s, color="#F4A261", alpha=0.25,
                     label="LP inhibitory event")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)

    axes[0].legend(loc="upper right", frameon=False, ncol=3, fontsize=8)
    fig.savefig(FIGURE_FILE, dpi=180)
    plt.show()
