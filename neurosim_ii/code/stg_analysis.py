"""Burst detection, pyloric rhythm scoring, and course plots."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stg_circuit import CELL_NAMES

# Prinz et al. (2004), Table 1: experimental mean ± 2 standard deviations.
PAPER_RANGES = {
    "period_s": (0.952, 2.067),
    "ab_duration_s": (0.317, 0.847),
    "lp_duration_s": (0.172, 0.625),
    "py_duration_s": (0.230, 0.830),
    "ab_lp_gap_s": (0.004, 0.439),
    "lp_py_gap_s": (-0.181, 0.059),
    "ab_lp_delay_s": (0.464, 1.142),
    "ab_py_delay_s": (0.709, 1.572),
    "ab_duty": (0.305, 0.464),
    "lp_duty": (0.146, 0.383),
    "py_duty": (0.240, 0.456),
    "ab_lp_gap_phase": (0.018, 0.278),
    "lp_py_gap_phase": (-0.108, 0.029),
    "lp_phase": (0.426, 0.640),
    "py_phase": (0.638, 0.877),
}

PLOT_LABELS = {
    "fast_ab_lp": "FAST AB/PD → LP", "fast_ab_py": "FAST AB/PD → PY",
    "fast_lp_ab": "FAST LP → AB/PD", "fast_lp_py": "FAST LP → PY",
    "fast_py_ab": "FAST PY → AB/PD", "fast_py_lp": "FAST PY → LP",
    "slow_ab_lp": "SLOW AB/PD → LP", "slow_ab_py": "SLOW AB/PD → PY",
    "slow_lp_ab": "SLOW LP → AB/PD", "slow_lp_py": "SLOW LP → PY",
    "slow_py_ab": "SLOW PY → AB/PD", "slow_py_lp": "SLOW PY → LP",
}
DEFAULT_PAIRS = (("fast_ab_lp", "fast_ab_py"),
                 ("fast_lp_ab", "fast_lp_py"),
                 ("fast_py_lp", "fast_lp_py"),
                 ("slow_ab_lp", "slow_ab_py"))
DEFAULT_HIST_EDGES = ("fast_ab_lp", "fast_ab_py", "fast_lp_ab",
                      "fast_lp_py", "fast_py_lp", "slow_ab_lp", "slow_ab_py")


def detect_bursts(spike_times_s, isi_threshold_s=0.10, min_spikes=2):
    """Return (start, end, spike count) for bursts separated by long ISIs."""
    times = np.asarray(spike_times_s, dtype=float)
    if times.size == 0:
        return []
    boundaries = np.r_[0, np.flatnonzero(np.diff(times) > isi_threshold_s) + 1,
                       times.size]
    return [(float(times[a]), float(times[b - 1]), int(b - a))
            for a, b in zip(boundaries[:-1], boundaries[1:])
            if b - a >= min_spikes]


def score_rhythm(spikes_s, transient_s=3.0, min_cycles=2,
                 gap_s=0.0, max_period_cv=0.20):
    """Report a sequence score and separate paper-range compliance.

    The six-point `score` is a course sequence diagnostic. `pyloric_like`
    requires the AB/PD–LP–PY sequence in each analyzed cycle.
    `compliant` additionally requires all 15 Table 1 features to fall in
    their experimental mean ± 2 SD ranges. This uses one fixed cell set,
    whereas the paper varied intrinsic neuron models as well.
    """
    bursts = [detect_bursts(s) for s in spikes_s]
    ab = [b for b in bursts[0] if b[0] >= transient_s]
    cycles = [(left, right) for left, right in zip(ab[:-1], ab[1:])]
    periods = np.diff([b[0] for b in ab])
    period_mean = float(np.mean(periods)) if len(periods) else np.nan
    period_cv = float(np.std(periods) / period_mean) if len(periods) > 1 else np.nan
    enough = len(cycles) >= min_cycles
    paired = []
    for left, right in cycles:
        lp = [b for b in bursts[1] if left[0] <= b[0] < right[0]]
        py = [b for b in bursts[2] if left[0] <= b[0] < right[0]]
        paired.append((left, right, lp, py))
    one_each = enough and all(len(lp) == len(py) == 1
                              for _, _, lp, py in paired)
    order = one_each and all(lp[0][0] < py[0][0]
                             for _, _, lp, py in paired)
    gap = one_each and all(ab_b[1] + gap_s < lp[0][0]
                            for ab_b, _, lp, _ in paired)
    lp_ends_first = one_each and all(lp[0][1] < py[0][1]
                                     for _, _, lp, py in paired)
    regular = enough and np.isfinite(period_cv) and period_cv <= max_period_cv
    criteria = (enough, one_each, order, gap, lp_ends_first, regular)
    score = int(sum(criteria))
    pyloric_like = bool(all(criteria))
    features = {name: np.nan for name in PAPER_RANGES}
    if one_each:
        observations = {name: [] for name in PAPER_RANGES}
        for ab_b, next_ab, lp_list, py_list in paired:
            lp, py = lp_list[0], py_list[0]
            period = next_ab[0] - ab_b[0]
            values = {
                "period_s": period,
                "ab_duration_s": ab_b[1] - ab_b[0],
                "lp_duration_s": lp[1] - lp[0],
                "py_duration_s": py[1] - py[0],
                "ab_lp_gap_s": lp[0] - ab_b[1],
                "lp_py_gap_s": py[0] - lp[1],
                "ab_lp_delay_s": lp[0] - ab_b[0],
                "ab_py_delay_s": py[0] - ab_b[0],
                "ab_duty": (ab_b[1] - ab_b[0]) / period,
                "lp_duty": (lp[1] - lp[0]) / period,
                "py_duty": (py[1] - py[0]) / period,
                "ab_lp_gap_phase": (lp[0] - ab_b[1]) / period,
                "lp_py_gap_phase": (py[0] - lp[1]) / period,
                "lp_phase": (lp[0] - ab_b[0]) / period,
                "py_phase": (py[0] - ab_b[0]) / period,
            }
            for name, value in values.items():
                observations[name].append(value)
        features = {name: float(np.mean(values))
                    for name, values in observations.items()}
    in_range = {name: np.isfinite(features[name]) and low <= features[name] <= high
                for name, (low, high) in PAPER_RANGES.items()}
    paper_score = sum(in_range.values())
    return {"score": score, "triphasic": bool(one_each and order),
            "pyloric_like": pyloric_like,
            "paper_score": paper_score,
            "compliant": bool(pyloric_like and paper_score == len(PAPER_RANGES)),
            "cycles": len(cycles),
            "period_s": period_mean, "period_cv": period_cv,
            "n_bursts_ab": len(bursts[0]), "n_bursts_lp": len(bursts[1]),
            "n_bursts_py": len(bursts[2]), **features}


def plot_traces(simulation, title="Three-cell pyloric circuit", path=None, show=True):
    """Voltage traces and spike raster for one circuit."""
    t = simulation["time_s"]
    v = simulation["voltage_mV"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 0.7]})
    colors = ("tab:blue", "tab:orange", "tab:green")
    for i, ax in enumerate(axes[:3]):
        ax.plot(t, v[i], lw=0.65, color=colors[i])
        ax.set_ylabel(f"{CELL_NAMES[i]}\n(mV)")
        ax.grid(alpha=0.2)
    for i, spikes in enumerate(simulation["spikes_s"]):
        axes[3].vlines(spikes, i - 0.3, i + 0.3, color=colors[i], lw=0.7)
    axes[3].set_yticks(range(3), CELL_NAMES)
    axes[3].set_ylim(-0.5, 2.5)
    axes[3].set_ylabel("Spikes")
    axes[3].set_xlabel("Time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    if show:
        plt.show()
    return fig, axes


def plot_synapses(fast, slow, path=None, show=True, color_range="auto"):
    """Show the two [source, target] conductance matrices in nS."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), constrained_layout=True)
    if color_range == "auto":
        vmin, vmax = 0.0, max(1.0, float(np.max(fast)), float(np.max(slow)))
    else:
        vmin, vmax = color_range
    for ax, matrix, title in zip(axes, (fast, slow), ("Fast", "Slow")):
        image = ax.imshow(matrix, cmap="Reds", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(3), CELL_NAMES)
        ax.set_yticks(range(3), CELL_NAMES)
        ax.set_xlabel("Target")
        ax.set_ylabel("Source")
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{matrix[i,j]:g}", ha="center", va="center")
    fig.colorbar(image, ax=axes, label="Conductance (nS)", shrink=0.8)
    if path:
        fig.savefig(path, dpi=150)
    if show:
        plt.show()
    return fig, axes


def _limit(settings, axis, key, auto_range):
    choice = settings.get(axis, "auto")
    if isinstance(choice, dict):
        choice = choice.get(key, "auto")
    return auto_range if choice == "auto" else tuple(choice)


# def plot_sweep(rows, output_dir, settings=None, values_nS=(0, 3, 10, 30, 100),
#                py_values_nS=(0, 1, 3, 10, 30, 100), show=True):
#     """Save conductance comparisons and compliant-conductance histograms.

#     `settings` accepts mode (scatter or heatmap), xlim/ylim (auto, a pair,
#     or per-column dict), color_range, heatmap_metric, heatmap_bins,
#     score_field, pairs, hist_edges, hist_filter, and hist_ylim. Auto axes span the full
#     configured variation levels, including any baseline value outside them.
#     """
#     if isinstance(rows, pd.DataFrame):
#         rows = rows.to_dict("records")
#     if not rows:
#         raise ValueError("plot_sweep needs at least one result row")
#     settings = {} if settings is None else dict(settings)
#     mode = settings.get("mode", "scatter")
#     if mode not in ("scatter", "heatmap"):
#         raise ValueError("plot mode must be 'scatter' or 'heatmap'")
#     score_field = settings.get("score_field", "paper_score")
#     heatmap_metric = settings.get("heatmap_metric", "pyloric_like_rate")
#     if heatmap_metric not in ("compliant_rate", "pyloric_like_rate", "mean_score"):
#         raise ValueError("invalid heatmap_metric")
#     pairs = settings.get("pairs", DEFAULT_PAIRS)
#     hist_edges = settings.get("hist_edges", DEFAULT_HIST_EDGES)
#     hist_filter = settings.get("hist_filter", "pyloric_like")
#     if hist_filter not in ("pyloric_like", "compliant"):
#         raise ValueError("hist_filter must be 'pyloric_like' or 'compliant'")
#     if not pairs or not hist_edges:
#         raise ValueError("pairs and hist_edges cannot be empty")
#     all_levels = np.array(sorted(set(values_nS) | set(py_values_nS)), dtype=float)
#     if not len(all_levels):
#         raise ValueError("variation levels cannot be empty")
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#     scores = np.array([r[score_field] for r in rows], dtype=float)
#     compliant = np.array([r["compliant"] for r in rows], dtype=bool)
#     hist_mask = np.array([r[hist_filter] for r in rows], dtype=bool)
#     figures = []
#     for xname, yname in pairs:
#         fig, ax = plt.subplots(figsize=(5.5, 4.5))
#         x = np.array([r[xname] for r in rows], dtype=float)
#         y = np.array([r[yname] for r in rows], dtype=float)
#         def full_range(data):
#             low = min(float(all_levels.min()), float(data.min()))
#             high = max(float(all_levels.max()), float(data.max()))
#             padding = max(0.5, (high - low) * 0.025)
#             return (low - padding, high + padding)
#         xlim = _limit(settings, "xlim", xname, full_range(x))
#         ylim = _limit(settings, "ylim", yname, full_range(y))
#         if mode == "scatter":
#             color_range = settings.get("color_range", "auto")
#             if color_range == "auto":
#                 color_range = (0, 15 if score_field == "paper_score" else 6)
#             artist = ax.scatter(x, y, c=scores, cmap="viridis",
#                                 vmin=color_range[0], vmax=color_range[1],
#                                 alpha=0.75)
#             color_label = f"{score_field}"
#         else:
#             if heatmap_metric == "compliant_rate":
#                 weights = compliant.astype(float)
#                 color_label = "PAPER COMPLIANT FRACTION"
#             elif heatmap_metric == "pyloric_like_rate":
#                 weights = np.array([r["pyloric_like"] for r in rows], dtype=float)
#                 color_label = "PYLORIC-LIKE FRACTION"
#             else:
#                 weights = scores
#                 color_label = f"MEAN {score_field}"
#             bins = settings.get("heatmap_bins", 8)
#             if isinstance(bins, int):
#                 bins = (bins, bins)
#             xedges = np.linspace(*xlim, bins[0] + 1)
#             yedges = np.linspace(*ylim, bins[1] + 1)
#             count = np.histogram2d(x, y, bins=(xedges, yedges))[0]
#             total = np.histogram2d(x, y, bins=(xedges, yedges), weights=weights)[0]
#             means = np.divide(total, count, out=np.full_like(total, np.nan),
#                               where=count > 0)
#             color_range = settings.get("color_range", "auto")
#             if color_range == "auto":
#                 color_range = ((0, 1) if heatmap_metric.endswith("_rate")
#                                else (0, 15 if score_field == "paper_score" else 6))
#             cmap = plt.get_cmap("viridis").copy()
#             cmap.set_bad("lightgray")
#             artist = ax.pcolormesh(xedges, yedges, np.ma.masked_invalid(means.T),
#                                    cmap=cmap, vmin=color_range[0],
#                                    vmax=color_range[1], shading="auto")
#         ax.set(xlabel=f"{PLOT_LABELS[xname]} (nS)",
#                ylabel=f"{PLOT_LABELS[yname]} (nS)", xlim=xlim, ylim=ylim)
#         fig.colorbar(artist, ax=ax, label=color_label)
#         fig.tight_layout()
#         fig.savefig(output_dir / f"{mode}_{xname}_{yname}.png", dpi=150)
#         if show:
#             plt.show()
#         figures.append(fig)
#     ncols = min(4, len(hist_edges))
#     nrows = int(np.ceil(len(hist_edges) / ncols))
#     fig, axes = plt.subplots(nrows, ncols, figsize=(3.2*ncols, 3*nrows),
#                              constrained_layout=True, squeeze=False)
#     for ax, name in zip(axes.flat, hist_edges):
#         values = np.array([r[name] for r, keep in zip(rows, hist_mask) if keep])
#         allowed = py_values_nS if name.endswith("_py") else values_nS
#         levels = sorted(set(allowed) | {float(r[name]) for r in rows})
#         counts = [int(np.sum(values == level)) for level in levels]
#         ax.bar([f"{level:g}" for level in levels], counts, edgecolor="black")
#         label = "PYLORIC-LIKE" if hist_filter == "pyloric_like" else "PAPER COMPLIANT"
#         ax.set(xlabel=f"{PLOT_LABELS[name]} (nS)", ylabel=f"{label} CIRCUITS")
#         hist_ylim = settings.get("hist_ylim", "auto")
#         if hist_ylim != "auto":
#             ax.set_ylim(hist_ylim)
#         ax.tick_params(axis="x", labelrotation=45)
#     for ax in list(axes.flat)[len(hist_edges):]:
#         ax.axis("off")
#     fig.savefig(output_dir / f"{hist_filter}_synapse_histograms.png", dpi=150)
#     if show:
#         plt.show()
#     figures.append(fig)
#     return figures



def plot_sweep(rows, output_dir, settings=None, values_nS=(0, 3, 10, 30, 100),
               py_values_nS=(0, 1, 3, 10, 30, 100), show=True):
    """Save conductance comparisons and compliant-conductance histograms.

    `settings` accepts mode (scatter or heatmap), xlim/ylim (auto, a pair,
    or per-column dict), color_range, heatmap_metric, heatmap_bins,
    score_field, pairs, hist_edges, hist_filter, hist_ylim, and
    num_bins_histogram.

    Auto axes span the full configured variation levels, including any
    baseline value outside them.
    """
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict("records")
    if not rows:
        raise ValueError("plot_sweep needs at least one result row")

    settings = {} if settings is None else dict(settings)

    mode = settings.get("mode", "scatter")
    if mode not in ("scatter", "heatmap"):
        raise ValueError("plot mode must be 'scatter' or 'heatmap'")

    score_field = settings.get("score_field", "paper_score")
    heatmap_metric = settings.get("heatmap_metric", "pyloric_like_rate")

    if heatmap_metric not in ("compliant_rate", "pyloric_like_rate", "mean_score"):
        raise ValueError("invalid heatmap_metric")

    pairs = settings.get("pairs", DEFAULT_PAIRS)
    hist_edges = settings.get("hist_edges", DEFAULT_HIST_EDGES)
    hist_filter = settings.get("hist_filter", "pyloric_like")

    if hist_filter not in ("pyloric_like", "compliant"):
        raise ValueError("hist_filter must be 'pyloric_like' or 'compliant'")

    if not pairs or not hist_edges:
        raise ValueError("pairs and hist_edges cannot be empty")

    num_bins_histogram = settings.get("num_bins_histogram", 10)
    if (
        isinstance(num_bins_histogram, bool)
        or not isinstance(num_bins_histogram, (int, np.integer))
        or num_bins_histogram < 1
    ):
        raise ValueError("num_bins_histogram must be a positive integer")

    all_levels = np.array(
        sorted(set(values_nS) | set(py_values_nS)),
        dtype=float
    )

    if not len(all_levels):
        raise ValueError("variation levels cannot be empty")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scores = np.array([r[score_field] for r in rows], dtype=float)
    compliant = np.array([r["compliant"] for r in rows], dtype=bool)
    hist_mask = np.array([r[hist_filter] for r in rows], dtype=bool)

    figures = []

    # ---------------------------------------------------------
    # Parameter-pair scatter plots or heatmaps
    # ---------------------------------------------------------
    for xname, yname in pairs:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))

        x = np.array([r[xname] for r in rows], dtype=float)
        y = np.array([r[yname] for r in rows], dtype=float)

        def full_range(data):
            low = min(float(all_levels.min()), float(data.min()))
            high = max(float(all_levels.max()), float(data.max()))
            padding = max(0.5, (high - low) * 0.025)
            return (low - padding, high + padding)

        xlim = _limit(settings, "xlim", xname, full_range(x))
        ylim = _limit(settings, "ylim", yname, full_range(y))

        if mode == "scatter":
            color_range = settings.get("color_range", "auto")

            if color_range == "auto":
                color_range = (
                    0,
                    15 if score_field == "paper_score" else 6
                )

            artist = ax.scatter(
                x, y,
                c=scores,
                cmap="viridis",
                vmin=color_range[0],
                vmax=color_range[1],
                alpha=0.75
            )

            color_label = f"{score_field}"

        else:
            if heatmap_metric == "compliant_rate":
                weights = compliant.astype(float)
                color_label = "PAPER COMPLIANT FRACTION"

            elif heatmap_metric == "pyloric_like_rate":
                weights = np.array(
                    [r["pyloric_like"] for r in rows],
                    dtype=float
                )
                color_label = "PYLORIC-LIKE FRACTION"

            else:
                weights = scores
                color_label = f"MEAN {score_field}"

            bins = settings.get("heatmap_bins", 8)

            if isinstance(bins, int):
                bins = (bins, bins)

            xedges = np.linspace(*xlim, bins[0] + 1)
            yedges = np.linspace(*ylim, bins[1] + 1)

            count = np.histogram2d(
                x, y, bins=(xedges, yedges)
            )[0]

            total = np.histogram2d(
                x, y, bins=(xedges, yedges), weights=weights
            )[0]

            means = np.divide(
                total,
                count,
                out=np.full_like(total, np.nan),
                where=count > 0
            )

            color_range = settings.get("color_range", "auto")

            if color_range == "auto":
                color_range = (
                    (0, 1)
                    if heatmap_metric.endswith("_rate")
                    else (0, 15 if score_field == "paper_score" else 6)
                )

            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("lightgray")

            artist = ax.pcolormesh(
                xedges,
                yedges,
                np.ma.masked_invalid(means.T),
                cmap=cmap,
                vmin=color_range[0],
                vmax=color_range[1],
                shading="auto"
            )

        ax.set(
            xlabel=f"{PLOT_LABELS[xname]} (nS)",
            ylabel=f"{PLOT_LABELS[yname]} (nS)",
            xlim=xlim,
            ylim=ylim
        )

        fig.colorbar(artist, ax=ax, label=color_label)
        fig.tight_layout()

        fig.savefig(
            output_dir / f"{mode}_{xname}_{yname}.png",
            dpi=150
        )

        if show:
            plt.show()

        figures.append(fig)

    # ---------------------------------------------------------
    # Histograms of compliant or pyloric-like networks
    # ---------------------------------------------------------
    ncols = min(4, len(hist_edges))
    nrows = int(np.ceil(len(hist_edges) / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.2 * ncols, 3 * nrows),
        constrained_layout=True,
        squeeze=False
    )

    for ax, name in zip(axes.flat, hist_edges):

        # Select parameter values only from networks passing the filter
        values = np.array([
            r[name]
            for r, keep in zip(rows, hist_mask)
            if keep
        ], dtype=float)

        # Determine the full parameter range, including configured levels
        allowed = py_values_nS if name.endswith("_py") else values_nS

        levels = np.array(
            sorted(set(allowed) | {float(r[name]) for r in rows}),
            dtype=float
        )

        # Create histogram bins spanning the full parameter range
        if len(levels) == 1:
            bin_range = (levels[0] - 0.5, levels[0] + 0.5)
        else:
            bin_range = (levels.min(), levels.max())

        ax.hist(
            values,
            bins=num_bins_histogram,
            range=bin_range,
            edgecolor="black",
            linewidth=0.8
        )

        label = (
            "PYLORIC-LIKE"
            if hist_filter == "pyloric_like"
            else "PAPER COMPLIANT"
        )

        ax.set(
            xlabel=f"{PLOT_LABELS[name]} (nS)",
            ylabel=f"{label} CIRCUITS"
        )

        hist_ylim = settings.get("hist_ylim", "auto")

        if hist_ylim != "auto":
            ax.set_ylim(hist_ylim)

    # Hide unused subplot axes
    for ax in list(axes.flat)[len(hist_edges):]:
        ax.axis("off")

    fig.savefig(
        output_dir / f"{hist_filter}_synapse_histograms.png",
        dpi=150
    )

    if show:
        plt.show()

    figures.append(fig)

    return figures
