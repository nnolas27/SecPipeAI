import unittest
from pathlib import Path
from src.evaluation.audit import evaluate, csv_rows, wilson


class AuditTests(unittest.TestCase):
    def test_boundary(self):
        rows = [(0, 0), (0, .5), (1, .49), (1, .5)]
        result = evaluate(rows, .5, .5, .5)
        self.assertTrue(result["passed"])
        self.assertEqual(result["counts"], dict(tn=1, fp=1, tp=1, fn=1))
        self.assertAlmostEqual(result["brier_score"], (.25+.51**2+.25)/4)
        self.assertFalse(evaluate(rows, .5, .51, .5)["passed"])
        self.assertFalse(evaluate(rows, .5, .5, .49)["passed"])

    def test_uncertainty(self):
        rows = list(csv_rows(Path("examples/synthetic.csv")))
        self.assertTrue(evaluate(rows, .5, .9, .05)["passed"])
        self.assertFalse(evaluate(rows, .5, .9, .05, True)["passed"])
        self.assertAlmostEqual(wilson(0, 100)[1], .0369935, places=6)

    def test_no_alerts(self):
        self.assertIsNone(evaluate([(0, 0), (1, 0)], .5, 0, 1)["precision"])

    def test_invalid(self):
        for rows in [[], [(0, .2)], [(1, .2)], [(0, .1), (2, .2)]]:
            with self.assertRaises(ValueError):
                evaluate(rows, .5, .9, .1)
        for x in [float("nan"), float("inf"), -1, 1.01]:
            with self.assertRaises(ValueError):
                evaluate([(0, 0), (1, x)], .5, .9, .1)

    def test_array_adapter(self):
        import tempfile
        from importlib.util import find_spec
        if find_spec("numpy") is None:
            self.skipTest("NumPy only needed for seed outputs")
        import numpy as np
        from src.evaluation.audit import arrays
        with tempfile.TemporaryDirectory() as folder:
            y, p = [Path(folder) / name for name in ("y.npy", "p.npy")]
            np.save(y, [0, 1])
            np.save(p, [.1, .9])
            self.assertTrue(evaluate(arrays(y, p), .5, .9, .1)["passed"])
            np.save(p, [.1])
            with self.assertRaises(ValueError):
                arrays(y, p)
