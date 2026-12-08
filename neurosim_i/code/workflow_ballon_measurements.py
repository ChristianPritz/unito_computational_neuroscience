#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 10:33:45 2026

@author: wormulon
"""

#simple and stupid code to estimate the crosssectional area of a deflating balloon

from balloon_ODE import *
from balloon_code import *
import matplotlib.pyplot as plt
import numpy as np



video_path = "/home/wormulon/Downloads/VID-20261127-WA0002.mp4"


measurements, timestamps, = analyse_balloon_video(
    video_path=video_path,
    calibration_frame=0,
    calibration_length_cm=10.0,
    measurement_interval_seconds=.25,
    show_segmentation=25,
)

vol = measurements[:,3]

idx = np.where(timestamps>2)[0][0]

vol = calculate_ellipsoid_volume(results[:,0], results[:,1])



plt.plot(timestamps, vol)


plt.plot(timestamps[0:60],vol[0:60])
