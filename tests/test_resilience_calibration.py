from pathlib import Path
import json
import unittest
import subprocess
import sys

from resilience_lab.calibration import CASES, assess, calibrated_ticks, verify_calibration
from resilience_lab.engine import digest

ROOT=Path(__file__).resolve().parents[1]
ARTIFACT=ROOT/"examples/resilience/evidence/held-out-worker-calibration.json"


class CalibrationTests(unittest.TestCase):
    def test_rounding_and_input_guards(self):
        self.assertEqual(calibrated_ticks([12_499_999]*12),12)
        self.assertEqual(calibrated_ticks([12_500_000]*12),13)
        for values in [[],[True]*12,[0]*12,[100_000_001]*12]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    calibrated_ticks(values)

    def test_tight_boundary_counterexample(self):
        # Hand-constructed trace: same nominal 12ms model, all observed jobs
        # admitted but complete 1ns after the deadline; preserve discrepancy.
        case=CASES[-1]
        trace=[{"scheduled_ms":t,"arrival_ns":t*1_000_000,"admitted":True,"start_ns":t*1_000_000,
                "finish_ns":t*1_000_000+12_000_001} for t in case.schedule_ms]
        result=assess(case,trace,12)
        self.assertEqual(result["predicted"]["completed"],4)
        self.assertEqual(result["measured"]["completed"],0)
        self.assertEqual(result["absolute_success_count_error"],4)
        self.assertIsNone(result["absolute_p95_ms_error"])

    def test_recorded_trace_recompute_and_tamper(self):
        evidence=json.loads(ARTIFACT.read_text())
        self.assertTrue(verify_calibration(evidence))
        repeat=ARTIFACT.with_name("held-out-worker-calibration-repeat.json")
        self.assertTrue(verify_calibration(json.loads(repeat.read_text())))
        evidence["summary"]["exact_success_count_trials"]=15
        evidence["evidence_sha256"]=digest({k:v for k,v in evidence.items() if k!="evidence_sha256"})
        self.assertFalse(verify_calibration(evidence))
        self.assertFalse(verify_calibration(None))

    def test_cli_recorded_report(self):
        result=subprocess.run([sys.executable,"-B","-m","resilience_lab","check-calibration",str(ARTIFACT)],
                              cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)


class ComparatorArtifactTests(unittest.TestCase):
    def test_fixture_and_recorded_cross_check(self):
        import importlib.util
        import hashlib
        spec=importlib.util.spec_from_file_location("offline_compare", ROOT/"research/comparators/compare.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fixture=json.loads(module.CASES.read_text())
        evidence=json.loads((module.CASES.parent/"matched-queue-evidence.json").read_text())
        self.assertEqual(evidence["case_file_sha256"],hashlib.sha256(module.CASES.read_bytes()).hexdigest())
        self.assertEqual(evidence["adapter_sha256"],hashlib.sha256(module.ADAPTER.read_bytes()).hexdigest())
        self.assertEqual(evidence["evidence_sha256"],digest({k:v for k,v in evidence.items() if k!="evidence_sha256"}))
        self.assertEqual(len(fixture),len(evidence["cases"]))
        for case,row in zip(fixture,evidence["cases"]):
            self.assertEqual(case["id"],row["id"])
            self.assertEqual(module.model_case(case),row["secpipe"])
            if case["expected"] is not None:
                self.assertEqual(row["secpipe"],case["expected"])
                self.assertEqual(row["stability_sim"],case["expected"])
                self.assertEqual(row["result"],"matched")
            else:
                self.assertNotEqual(row["secpipe"],row["stability_sim"])
                self.assertEqual(row["result"],"boundary_not_matched")


if __name__=="__main__":
    unittest.main()
