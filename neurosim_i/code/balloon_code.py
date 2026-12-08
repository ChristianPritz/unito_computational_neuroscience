#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semi-manual balloon measurement from video.

At regular time intervals, the user clicks four points on the balloon:
  1-2: endpoints of the longitudinal (major) diameter
  3-4: endpoints of the shorter (minor) diameter

Diameters, projected ellipse area and prolate-ellipsoid volume are
interpolated/calculated for every video frame. Ellipse outlines are used
only for the optional visual summary and are not returned.
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox


def select_calibration_line(frame):
    """Ask the user to click the two ends of a known-length calibration line."""
    points = []
    window = "Calibration: click two endpoints"

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)

    while True:
        shown = frame.copy()
        cv2.putText(
            shown, "Click two calibration endpoints; ENTER=confirm, R=reset, ESC=cancel",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )
        for point in points:
            cv2.circle(shown, point, 6, (0, 0, 255), -1)
        if len(points) == 2:
            cv2.line(shown, points[0], points[1], (0, 0, 255), 2)
        cv2.imshow(window, shown)

        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(window)
            raise RuntimeError("Calibration cancelled by user.")
        if key in (ord("r"), ord("R")):
            points.clear()
        if key in (10, 13) and len(points) == 2:
            break

    cv2.destroyWindow(window)
    pixel_length = float(np.linalg.norm(np.subtract(points[0], points[1])))
    if pixel_length <= 0:
        raise ValueError("Calibration line has zero length.")
    return pixel_length


def measure_frame(frame, measurement_number, total_measurements, frame_index):
    """
    Collect four clicks in a fixed order.
    Returns (centre_x, centre_y, major_px, minor_px, angle_radians).
    """
    points = []
    window = "Balloon measurement"

    instructions = [
        "1/4: Click one END of the LONGITUDINAL diameter",
        "2/4: Click the OTHER end of the LONGITUDINAL diameter",
        "3/4: Click one END of the SHORT diameter",
        "4/4: Click the OTHER end of the SHORT diameter",
    ]

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)

    while True:
        shown = frame.copy()
        remaining = total_measurements - measurement_number
        step = min(len(points), 3)
        status = (
            f"Measurement {measurement_number}/{total_measurements} | "
            f"{remaining} frame(s) including this one still to complete"
        )
        cv2.putText(shown, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (0, 255, 255), 2)
        cv2.putText(shown, instructions[step], (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)
        cv2.putText(shown, "ENTER=accept after 4 clicks | R=reset | ESC=cancel",
                    (10, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        for i, point in enumerate(points):
            cv2.circle(shown, point, 6, (0, 0, 255), -1)
            cv2.putText(shown, str(i + 1), (point[0] + 8, point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if len(points) >= 2:
            cv2.line(shown, points[0], points[1], (0, 255, 0), 2)
        if len(points) == 4:
            cv2.line(shown, points[2], points[3], (255, 180, 0), 2)

        cv2.imshow(window, shown)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyWindow(window)
            raise RuntimeError("Balloon measurement cancelled by user.")
        if key in (ord("r"), ord("R")):
            points.clear()
        if key in (10, 13) and len(points) == 4:
            break

    cv2.destroyWindow(window)

    p1, p2, p3, p4 = [np.asarray(p, dtype=float) for p in points]
    major_vector = p2 - p1
    minor_vector = p4 - p3
    major_px = float(np.linalg.norm(major_vector))
    minor_px = float(np.linalg.norm(minor_vector))

    if major_px <= 0 or minor_px <= 0:
        raise ValueError("A measured diameter has zero length.")

    # The midpoints of the two diameter lines should coincide. Averaging
    # them makes the centre estimate less sensitive to click imprecision.
    centre_major = (p1 + p2) / 2.0
    centre_minor = (p3 + p4) / 2.0
    centre = (centre_major + centre_minor) / 2.0

    # Store the orientation of the longitudinal axis.
    angle = float(np.arctan2(major_vector[1], major_vector[0]))

    # Ensure major >= minor even if the user clicked them in the wrong order.
    if minor_px > major_px:
        major_px, minor_px = minor_px, major_px
        angle = float(np.arctan2(minor_vector[1], minor_vector[0]))

    return centre[0], centre[1], major_px, minor_px, angle


def make_ellipse_contour(cx, cy, major_px, minor_px, angle, samples=120):
    """Create an OpenCV contour for the measured/interpolated ellipse."""
    theta = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    local_x = (major_px / 2.0) * np.cos(theta)
    local_y = (minor_px / 2.0) * np.sin(theta)

    cos_a, sin_a = np.cos(angle), np.sin(angle)
    x = cx + local_x * cos_a - local_y * sin_a
    y = cy + local_x * sin_a + local_y * cos_a

    points = np.column_stack((x, y))
    return np.round(points).astype(np.int32).reshape(-1, 1, 2)


def plot_outline_summary(video_path, selected_indices, contours, timestamps,
                         max_examples=8):
    """Display representative video frames with their interpolated outlines."""
    import matplotlib.pyplot as plt

    if len(selected_indices) == 0:
        return

    if len(selected_indices) > max_examples:
        positions = np.linspace(0, len(selected_indices) - 1, max_examples)
        selected_indices = [selected_indices[int(round(p))] for p in positions]

    cap = cv2.VideoCapture(video_path)
    n = len(selected_indices)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)

    for ax, idx in zip(axes[0], selected_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            ax.axis("off")
            continue

        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        contour = contours.get(idx) if isinstance(contours, dict) else contours[idx]
        if contour is not None:
            xy = contour[:, 0, :]
            xy = np.vstack((xy, xy[0]))
            ax.plot(xy[:, 0], xy[:, 1], linewidth=1.5)

        ax.set_title(f"Frame {idx} | {timestamps[idx]:.2f} s")
        ax.set_aspect("equal")
        ax.axis("off")

    cap.release()
    fig.tight_layout()
    plt.show()


def analyse_balloon_video(
    video_path=None,
    calibration_frame=0,
    calibration_length_cm=10.0,
    measurement_interval_seconds=1.0,
    show_segmentation=6,
):
    """
    Semi-manually measure a balloon in a video.

    Parameters
    ----------
    video_path : str or None
        Video path. If None, a file picker is opened.
    calibration_frame : int
        Frame used to select the calibration line.
    calibration_length_cm : float
        Real-world length represented by the clicked calibration line.
    measurement_interval_seconds : float
        Time between manually measured frames.
    show_segmentation : int
        Number of representative frames to show in the outline summary.
        Set to 0 to suppress the summary.

    Returns
    -------
    results : ndarray, shape (number_of_frames, 4)
        Columns: major_diameter_cm, minor_diameter_cm,
        projected_ellipse_area_cm2, prolate_ellipsoid_volume_cm3.
    timestamps : ndarray
        Timestamp in seconds for every video frame.

    Volume assumption
    -----------------
    The balloon is approximated as a prolate ellipsoid whose longitudinal
    diameter is the major diameter and whose two transverse diameters are
    both approximated by the measured minor diameter:
        V = pi/6 * major_diameter * minor_diameter**2
    This assumes the balloon is approximately axisymmetric.
    """
    root = tk.Tk()
    root.withdraw()
    cap = None

    try:
        if video_path is None:
            video_path = filedialog.askopenfilename(
                title="Select balloon video",
                filetypes=[
                    ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                    ("All files", "*.*"),
                ],
            )
        if not video_path:
            raise ValueError("No video selected.")
        if calibration_length_cm <= 0:
            raise ValueError("Calibration length must be positive.")
        if measurement_interval_seconds <= 0:
            raise ValueError("measurement_interval_seconds must be positive.")
        if not isinstance(show_segmentation, (int, np.integer)) or show_segmentation < 0:
            raise ValueError("show_segmentation must be a non-negative integer.")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if frame_count <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Could not determine video frame count or frame rate.")
        if not 0 <= calibration_frame < frame_count:
            raise ValueError("calibration_frame is outside the video.")

        # Read the calibration frame.
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(calibration_frame))
        ok, calibration_image = cap.read()
        if not ok:
            raise ValueError("Could not read calibration frame.")

        pixel_length = select_calibration_line(calibration_image)
        pixels_per_cm = pixel_length / calibration_length_cm
        print(f"Calibration: {pixels_per_cm:.3f} pixels/cm")

        # Choose regularly spaced frames, and include the final frame.
        interval_frames = max(1, int(round(measurement_interval_seconds * fps)))
        measurement_indices = list(range(0, frame_count, interval_frames))
        if measurement_indices[-1] != frame_count - 1:
            measurement_indices.append(frame_count - 1)

        measured = []
        total = len(measurement_indices)

        for number, frame_index in enumerate(measurement_indices, start=1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {frame_index}.")

            measurement = measure_frame(
                frame,
                measurement_number=number,
                total_measurements=total,
                frame_index=frame_index,
            )
            measured.append(measurement)

        cap.release()
        cap = None
        cv2.destroyAllWindows()

        measured = np.asarray(measured, dtype=float)
        measured_centres = measured[:, 0:2]
        measured_major = measured[:, 2]
        measured_minor = measured[:, 3]
        measured_angles = np.unwrap(measured[:, 4])

        all_frames = np.arange(frame_count, dtype=float)

        # Linear interpolation of centre, diameters and unwrapped orientation.
        centre_x = np.interp(all_frames, measurement_indices, measured_centres[:, 0])
        centre_y = np.interp(all_frames, measurement_indices, measured_centres[:, 1])
        major_px = np.interp(all_frames, measurement_indices, measured_major)
        minor_px = np.interp(all_frames, measurement_indices, measured_minor)
        angles = np.interp(all_frames, measurement_indices, measured_angles)

        major_cm = major_px / pixels_per_cm
        minor_cm = minor_px / pixels_per_cm
        ellipse_area_cm2 = np.pi * major_cm * minor_cm / 4.0

        # Approximate the balloon as a prolate ellipsoid:
        # V = 4/3*pi*(L/2)*(D/2)*(D/2) = pi/6*L*D^2.
        volume_cm3 = (np.pi / 6.0) * major_cm * minor_cm**2

        results = np.column_stack(
            (major_cm, minor_cm, ellipse_area_cm2, volume_cm3)
        )

        # Create outlines only for the optional visual summary.
        # They are not included in the function's return values.
        summary_indices = np.linspace(
            0, frame_count - 1,
            min(int(show_segmentation), frame_count),
            dtype=int,
        ).tolist() if show_segmentation else []

        summary_contours = {
            i: make_ellipse_contour(
                centre_x[i], centre_y[i], major_px[i], minor_px[i], angles[i]
            )
            for i in summary_indices
        }

        timestamps = all_frames / fps

        print(
            "\nColumns: major_diameter_cm, minor_diameter_cm, "
            "projected_ellipse_area_cm2, prolate_ellipsoid_volume_cm3"
        )
        print("Result shape:", results.shape)

        if show_segmentation:
            plot_outline_summary(
                video_path,
                summary_indices,
                summary_contours,
                timestamps,
                max_examples=int(show_segmentation),
            )

        return results, timestamps

    except Exception as exc:
        try:
            messagebox.showerror("Balloon measurement error", str(exc), parent=root)
        except tk.TclError:
            pass
        raise
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        try:
            root.destroy()
        except tk.TclError:
            pass


if __name__ == "__main__":
    measurements, timestamps = analyse_balloon_video(
        video_path=None,
        calibration_frame=50,
        calibration_length_cm=10.0,
        measurement_interval_seconds=1.0,
        show_segmentation=6,
    )

    print("First five measurements:")
    print(measurements[:5])
    print("Maximum estimated volume (cm^3):", np.nanmax(measurements[:, 3]))