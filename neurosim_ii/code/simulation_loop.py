"""Reproducible, parallel sweep of the seven STG synaptic conductances."""

from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from stg_circuit import FAST_BASELINE, SLOW_BASELINE, simulate_circuit
from stg_analysis import score_rhythm, PLOT_LABELS

MATRIX_COLUMNS = {
    "fast_ab_lp": ("fast", 0, 1), "fast_ab_py": ("fast", 0, 2),
    "fast_lp_ab": ("fast", 1, 0), "fast_lp_py": ("fast", 1, 2),
    "fast_py_ab": ("fast", 2, 0), "fast_py_lp": ("fast", 2, 1),
    "slow_ab_lp": ("slow", 0, 1), "slow_ab_py": ("slow", 0, 2),
    "slow_lp_ab": ("slow", 1, 0), "slow_lp_py": ("slow", 1, 2),
    "slow_py_ab": ("slow", 2, 0), "slow_py_lp": ("slow", 2, 1),
}
PAPER_VALUES_NS = (0.0, 3.0, 10.0, 30.0, 100.0)
PY_VALUES_NS = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)


def make_design(n_sims=24, design="random", seed=42,
                values_nS=PAPER_VALUES_NS, py_values_nS=PY_VALUES_NS,
                baseline_fast=FAST_BASELINE, baseline_slow=SLOW_BASELINE,
                vary_existing_only=True):
    """Return baseline plus sampled conductance matrices.

    `random` independently samples each eligible connection.
    `one_at_a_time` changes one eligible conductance per trial across its
    value list and ignores n_sims. With the default baseline and
    vary_existing_only=True, it runs 39 designs.
    All intrinsic neuron parameters remain fixed.
    """
    if design not in ("random", "one_at_a_time"):
        raise ValueError("design must be 'random' or 'one_at_a_time'")
    if int(n_sims) != n_sims or n_sims < 1:
        raise ValueError("n_sims must be a positive integer")
    values = np.asarray(values_nS, dtype=float)
    py_values = np.asarray(py_values_nS, dtype=float)
    if any(len(v) == 0 or not np.all(np.isfinite(v)) or np.any(v < 0)
           for v in (values, py_values)):
        raise ValueError("synapse value lists must be finite and nonnegative")
    baseline_fast = np.asarray(baseline_fast, dtype=float)
    baseline_slow = np.asarray(baseline_slow, dtype=float)
    for name, matrix in (("fast", baseline_fast), ("slow", baseline_slow)):
        if (matrix.shape != (3, 3) or not np.all(np.isfinite(matrix))
                or np.any(matrix < 0) or np.any(np.diag(matrix) != 0)):
            raise ValueError(f"baseline {name} must be a finite, nonnegative 3x3 matrix with zero diagonal")
    edges = [(kind, source, target)
             for kind, source, target in MATRIX_COLUMNS.values()
             if (baseline_fast if kind == "fast" else baseline_slow)[source, target] > 0
             or not vary_existing_only]
    designs = [(baseline_fast.copy(), baseline_slow.copy())]
    if design == "random":
        rng = np.random.default_rng(seed)
        for _ in range(n_sims - 1):
            fast, slow = baseline_fast.copy(), baseline_slow.copy()
            for kind, source, target in edges:
                options = py_values if target == 2 else values
                (fast if kind == "fast" else slow)[source, target] = rng.choice(options)
            designs.append((fast, slow))
    else:
        for kind, source, target in edges:
            options = py_values if target == 2 else values
            for value in options:
                fast, slow = baseline_fast.copy(), baseline_slow.copy()
                (fast if kind == "fast" else slow)[source, target] = value
                designs.append((fast, slow))
    return designs


def _run_trial(index, fast, slow, duration_s, dt_ms, transient_s):
    simulation = simulate_circuit(fast, slow, duration_s=duration_s, dt_ms=dt_ms)
    metrics = score_rhythm(simulation["spikes_s"], transient_s=transient_s)
    row = {"trial": index, **metrics}
    for name, (kind, source, target) in MATRIX_COLUMNS.items():
        row[name] = float((fast if kind == "fast" else slow)[source, target])
    return row


def matrices_from_row(row):
    """Reconstruct both 3x3 matrices from a saved sweep row."""
    fast, slow = np.zeros((3, 3)), np.zeros((3, 3))
    for name, (kind, source, target) in MATRIX_COLUMNS.items():
        (fast if kind == "fast" else slow)[source, target] = float(row.get(name, 0))
    return fast, slow


def _progress(done, total, pyloric_like, compliant):
    width = 25
    filled = round(width * done / total)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {done}/{total} | PYLORIC-LIKE: {pyloric_like} | PAPER COMPLIANT: {compliant}",
          end="\n" if done == total else "", flush=True)


def summarize_conductances(rows):
    """Counts and match rates for each sampled strength on every edge."""
    if isinstance(rows, pd.DataFrame):
        rows = rows.to_dict("records")
    summary = []
    for name in MATRIX_COLUMNS:
        for value in sorted({float(row[name]) for row in rows}):
            selected = [row for row in rows if float(row[name]) == value]
            n = len(selected)
            like = sum(bool(row["pyloric_like"]) for row in selected)
            compliant = sum(bool(row["compliant"]) for row in selected)
            summary.append({"edge": name, "edge_label": PLOT_LABELS[name],
                            "conductance_nS": value,
                            "n_circuits": n, "n_pyloric_like": like,
                            "pyloric_like_rate": like / n,
                            "n_paper_compliant": compliant,
                            "paper_compliant_rate": compliant / n,
                            "mean_paper_score": float(np.mean(
                                [row["paper_score"] for row in selected]))})
    return summary


def sim_loop(n_sims=24, design="random", seed=42, n_jobs=2,
             duration_s=7.0, dt_ms=0.1, transient_s=3.0,
             output_dir=None, values_nS=PAPER_VALUES_NS,
             py_values_nS=PY_VALUES_NS, baseline_fast=FAST_BASELINE,
             baseline_slow=SLOW_BASELINE, vary_existing_only=True):
    """Simulate a conductance sweep and return a pandas DataFrame.

    Progress reports both completed trials and the count meeting every
    pyloric criterion. Results are sorted by trial despite worker completion
    order. `output_dir` writes CSV files and a compact NPZ for later analysis.
    """
    designs = make_design(n_sims, design, seed, values_nS, py_values_nS,
                          baseline_fast, baseline_slow, vary_existing_only)
    total = len(designs)
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero")
    jobs = (delayed(_run_trial)(i, fast, slow, duration_s, dt_ms, transient_s)
            for i, (fast, slow) in enumerate(designs))
    results = []
    compliant = 0
    pyloric_like = 0
    _progress(0, total, pyloric_like, compliant)
    for row in Parallel(n_jobs=n_jobs, return_as="generator_unordered",
                        batch_size=1)(jobs):
        results.append(row)
        pyloric_like += bool(row["pyloric_like"])
        compliant += bool(row["compliant"])
        _progress(len(results), total, pyloric_like, compliant)
    results.sort(key=lambda row: row["trial"])
    rows = pd.DataFrame.from_records(results)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out / "stg_sweep.csv", index=False)
        pd.DataFrame.from_records(summarize_conductances(rows)).to_csv(
            out / "stg_conductance_summary.csv", index=False)
        np.savez_compressed(out / "stg_sweep.npz",
                            fast=np.stack([x[0] for x in designs]),
                            slow=np.stack([x[1] for x in designs]),
                            scores=np.array([r["score"] for r in results]),
                            paper_scores=np.array([r["paper_score"] for r in results]),
                            pyloric_like=np.array([r["pyloric_like"] for r in results]),
                            compliant=np.array([r["compliant"] for r in results]))
    return rows
