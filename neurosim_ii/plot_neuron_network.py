
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import FancyArrowPatch, Circle
from matplotlib.lines import Line2D


def plot_neuron_network(
    neuron_names,
    A_fast,
    A_slow,
    colors,
    width_range,
    positions,
    node_size=0.16,
    node_color="#F5F5F5",
    node_edge_color="#303030",
    node_linewidth=1.8,
    font_size=14,
    lane_spacing=0.20,
    endpoint_gap=3.0,
    figsize=(8, 6),
    ax=None,
    title="Neural circuit",
):
    """
    Plot a directed neural network with fast and slow connections.

    A[i, j] represents a connection from neuron i to neuron j.

    Positive weights: excitatory arrowheads.
    Negative weights: inhibitory T-bars.

    Fast and slow connections use separate lanes. Reciprocal
    connections are drawn on opposite sides of the node pair.

    Parameters
    ----------
    width_range : dict
        Fixed global mapping for arrow widths, e.g.:

        {
            "matrix_values": [0, 150],
            "arrow_width": [1, 8]
        }

        Absolute synaptic weights are mapped to arrow widths.
        Values outside the specified matrix range are clipped.
    """

    # ---------------------------------------------------------
    # 1. Validate inputs
    # ---------------------------------------------------------

    neuron_names = list(neuron_names)
    A_fast = np.asarray(A_fast, dtype=float)
    A_slow = np.asarray(A_slow, dtype=float)
    colors = np.asarray(colors, dtype=float)
    positions = np.asarray(positions, dtype=float)

    n = len(neuron_names)

    if A_fast.shape != (n, n) or A_slow.shape != (n, n):
        raise ValueError("Adjacency matrices must have shape (N, N).")

    if positions.shape != (n, 2):
        raise ValueError("positions must have shape (N, 2).")

    if colors.shape != (2, 3):
        raise ValueError("colors must have shape (2, 3).")

    if not np.all(np.isfinite(A_fast)) or not np.all(np.isfinite(A_slow)):
        raise ValueError("Adjacency matrices must contain finite values.")

    if not np.all(np.isfinite(positions)):
        raise ValueError("Neuron positions must be finite.")

    if not np.all(np.isfinite(colors)) or np.any(colors < 0) or np.any(colors > 1):
        raise ValueError("RGB colours must be between 0 and 1.")

    # Validate fixed global width mapping.
    required_keys = {"matrix_values", "arrow_width"}

    if not isinstance(width_range, dict) or not required_keys.issubset(width_range):
        raise ValueError(
            'width_range must contain "matrix_values" and "arrow_width".'
        )

    matrix_min, matrix_max = width_range["matrix_values"]
    min_width, max_width = width_range["arrow_width"]

    if not np.all(np.isfinite([matrix_min, matrix_max, min_width, max_width])):
        raise ValueError("Width mapping values must be finite.")

    if matrix_max <= matrix_min:
        raise ValueError("matrix_values must have an increasing range.")

    if min_width <= 0 or max_width < min_width:
        raise ValueError("arrow_width must satisfy 0 < min_width <= max_width.")

    if node_size <= 0 or lane_spacing <= 0 or endpoint_gap < 0:
        raise ValueError("Node size and lane spacing must be positive.")

    if np.any(np.diag(A_fast) != 0) or np.any(np.diag(A_slow) != 0):
        raise ValueError("Self-connections are not supported.")

    # ---------------------------------------------------------
    # 2. Collect edges and apply FIXED global width mapping
    # ---------------------------------------------------------

    edges = []

    for matrix, color, connection_type in [
        (A_fast, colors[0], "Fast"),
        (A_slow, colors[1], "Slow"),
    ]:

        for i in range(n):
            for j in range(n):

                weight = matrix[i, j]

                if weight != 0:

                    # Use absolute synaptic strength.
                    abs_weight = abs(weight)

                    # Clip to the fixed global matrix range.
                    clipped_weight = np.clip(
                        abs_weight,
                        matrix_min,
                        matrix_max
                    )

                    # Fixed linear mapping.
                    arrow_width = min_width + (
                        (clipped_weight - matrix_min)
                        / (matrix_max - matrix_min)
                    ) * (max_width - min_width)

                    edges.append({
                        "source": i,
                        "target": j,
                        "weight": weight,
                        "color": color,
                        "type": connection_type,
                        "width": arrow_width,
                    })

    # ---------------------------------------------------------
    # 3. Create figure and establish coordinate limits
    # ---------------------------------------------------------

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    ax.set_aspect("equal")
    ax.axis("off")

    x_range = np.ptp(positions[:, 0]) if n > 1 else 1
    y_range = np.ptp(positions[:, 1]) if n > 1 else 1

    margin = max(x_range, y_range, 1) * 0.45

    ax.set_xlim(
        positions[:, 0].min() - margin,
        positions[:, 0].max() + margin
    )

    ax.set_ylim(
        positions[:, 1].min() - margin,
        positions[:, 1].max() + margin
    )

    # Force transform calculation before converting node radius.
    fig.canvas.draw()

    # ---------------------------------------------------------
    # 4. Convert node radius into points
    # ---------------------------------------------------------

    centre = ax.transData.transform((0, 0))
    radius_point = ax.transData.transform((node_size, 0))

    node_radius_points = (
        np.linalg.norm(radius_point - centre)
        * 72 / fig.dpi
    )

    endpoint_shrink = node_radius_points + endpoint_gap

    # ---------------------------------------------------------
    # 5. Draw connections using four separate lanes
    # ---------------------------------------------------------

    for edge in edges:

        i = edge["source"]
        j = edge["target"]

        x1, y1 = positions[i]
        x2, y2 = positions[j]

        # Canonical ordering of the neuron pair.
        low = min(i, j)

        # Direction determines which side of the pair is used.
        direction = 1 if i == low else -1

        # Fast and slow occupy different lanes.
        if edge["type"] == "Fast":
            lane = 1
        else:
            lane = 2

        rad = direction * lane * lane_spacing

        if i > j:
            rad *= -1

        # Positive: arrowhead.
        # Negative: inhibitory bar.
        arrow_style = "-|>" if edge["weight"] > 0 else "-["

        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=arrow_style,
            connectionstyle=f"arc3,rad={rad}",
            mutation_scale=14,
            linewidth=edge["width"],
            color=edge["color"],
            shrinkA=endpoint_shrink,
            shrinkB=endpoint_shrink,
            capstyle="round",
            joinstyle="round",
            zorder=2,
        )

        ax.add_patch(arrow)

    # ---------------------------------------------------------
    # 6. Draw neurons
    # ---------------------------------------------------------

    for i, (x, y) in enumerate(positions):

        circle = Circle(
            (x, y),
            radius=node_size,
            facecolor=node_color,
            edgecolor=node_edge_color,
            linewidth=node_linewidth,
            zorder=5,
        )

        ax.add_patch(circle)

        ax.text(
            x,
            y,
            neuron_names[i],
            ha="center",
            va="center",
            fontsize=font_size,
            fontweight="bold",
            color="#202020",
            zorder=6,
        )

    # ---------------------------------------------------------
    # 7. Legend
    # ---------------------------------------------------------

    legend_elements = [
        Line2D(
            [0], [0],
            color=colors[0],
            linewidth=3,
            label="Fast connection",
        ),
        Line2D(
            [0], [0],
            color=colors[1],
            linewidth=3,
            label="Slow connection",
        ),
        Line2D(
            [0], [0],
            color="#555555",
            linewidth=2,
            marker=">",
            markersize=7,
            label="Excitatory (+)",
        ),
        Line2D(
            [0], [0],
            color="#555555",
            linewidth=2,
            marker="|",
            markersize=10,
            label="Inhibitory (-)",
        ),
    ]

    # ax.legend(
    #     handles=legend_elements,
    #     loc="upper right",
    #     frameon=False,
    #     fontsize=9,
    # )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    plt.tight_layout()

    return fig, ax
