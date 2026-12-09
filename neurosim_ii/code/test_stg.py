"""Focused checks for paper-range scoring and topology sampling."""

import unittest
import numpy as np
from stg_analysis import score_rhythm
from stg_circuit import FAST_BASELINE, SLOW_BASELINE
from simulation_loop import make_design


class STGChecks(unittest.TestCase):
    def test_table1_example_and_order(self):
        # A 1.5 s rhythm with all 15 mean features inside Table 1 ranges.
        starts = (3.0, 4.5, 6.0, 7.5)
        def bursts(delay, duration):
            return np.concatenate([
                np.linspace(start + delay, start + delay + duration,
                            int(round(duration / 0.05)) + 1)
                for start in starts
            ])
        ab = bursts(0.0, 0.6)
        lp = bursts(0.8, 0.4)
        py = bursts(1.15, 0.5)  # PY may continue past the next AB/PD onset.
        result = score_rhythm((ab, lp, py))
        self.assertEqual(result["paper_score"], 15)
        self.assertTrue(result["compliant"])
        self.assertFalse(score_rhythm((ab, py, lp))["pyloric_like"])

    def test_existing_only_never_inserts_edges(self):
        designs = make_design(n_sims=12, seed=5, vary_existing_only=True)
        for fast, slow in designs:
            self.assertTrue(np.all(fast[FAST_BASELINE == 0] == 0))
            self.assertTrue(np.all(slow[SLOW_BASELINE == 0] == 0))
        exploratory = make_design(n_sims=12, seed=5, vary_existing_only=False)
        self.assertTrue(any(np.any(fast[FAST_BASELINE == 0] > 0)
                            or np.any(slow[SLOW_BASELINE == 0] > 0)
                            for fast, slow in exploratory))


if __name__ == "__main__":
    unittest.main()
