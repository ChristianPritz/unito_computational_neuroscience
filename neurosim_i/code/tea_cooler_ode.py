#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 16:56:07 2026

@author: wormulon
"""
import numpy as np

def tea_cooler_ode(T_room,T_0,k,duration,dt):

    # Time vector
    time_points = np.arange(0, duration, dt)
    
    # Allocate temperature array
    T_t = np.zeros_like(time_points)
    T_t[0] = T_0
    
    # Forward Euler integration
    for i in range(1, len(time_points)):
        cooling = -k * (T_t[i - 1] - T_room)
        T_t[i] = T_t[i - 1] + dt * cooling
    return T_t

def tea_cooler_solver(time_points, T_room, T_0, dt, k):

    # Check that time_points are equally spaced by dt
    time_steps = np.diff(time_points)

    if not np.all(np.isclose(time_steps, dt)):
        raise ValueError(
            "time_points must be equally spaced by dt. "
            f"Expected dt = {dt}, but found intervals: {time_steps}"
        )

    # Allocate temperature array
    T_t = np.zeros_like(time_points, dtype=float)
    T_t[0] = T_0

    # Forward Euler integration
    for i in range(1, len(time_points)):

        cooling = -k * (T_t[i - 1] - T_room)

        T_t[i] = T_t[i - 1] + dt * cooling

    return T_t