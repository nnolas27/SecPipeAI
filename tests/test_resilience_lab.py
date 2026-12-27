from dataclasses import asdict
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from resilience_lab.engine import Scenario, POLICIES, simulate, report, digest, verify
from resilience_lab.__main__ import dashboard
from resilience_lab.sweep import sweep

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "examples/resilience/campus-registration.json"
OVERLOAD = ROOT / "examples/resilience/overloaded-capacity.json"

def scenario(path=SCENARIO, **changes):
    return Scenario.read({**json.loads(path.read_text()), **changes})

class EngineTests(unittest.TestCase):
    def test_determinism_and_evidence(self):
        s = scenario()
        first = report(s)
        self.assertEqual(first,report(s))
        self.assertTrue(verify(first))
        self.assertEqual(first["scenario_sha256"],digest(asdict(s)))

    def test_hash_tampering(self):
        a=report(scenario())
        a["outcomes"][0]["successful_requests"] += 1
        self.assertFalse(verify(a))
        a["report_sha256"]=digest({k:v for k,v in a.items() if k!="report_sha256"})
        self.assertFalse(verify(a))

    def test_malformed_evidence(self):
        for invalid in [None, [], {}, {"scenario":[]}, {"report_sha256":"bad"}]:
            self.assertFalse(verify(invalid))

    def test_conservation_and_bounds(self):
        s=scenario()
        for p in POLICIES:
            with self.subTest(policy=p.name):
                r=simulate(s,p)
                self.assertEqual(r["requests"],s.arrivals*s.ticks)
                self.assertGreaterEqual(r["success_fraction"],0)
                self.assertLessEqual(r["success_fraction"],1)
                self.assertLessEqual(r["peak_waiting"],s.queue_limit)
                self.assertEqual(r["attempts"],r["requests"]+r["retries"])
                self.assertLessEqual(r["attempts"],r["requests"]*(s.max_retries+1))
                self.assertEqual(r["attempts"],r["queue_rejected"]+r["stale_shed"]+r["completed_attempts"]+r["outstanding_at_end"])
                self.assertTrue(all(x["busy"]<=s.workers for x in r["series"]))
                self.assertEqual(sum(round(x["success_fraction"]*s.arrivals) for x in r["series"]),r["successful_requests"])

    def test_normal_capacity_and_no_retries(self):
        s=scenario(slow_service_ticks=2)
        for p in POLICIES:
            r=simulate(s,p)
            self.assertEqual(r["success_fraction"],1)
            self.assertEqual(r["retries"],0)

    def test_negative_control_does_not_claim_success(self):
        r=report(scenario(OVERLOAD))
        self.assertFalse(r["comparison"]["candidate_meets_demo_policy"])

    def test_demo_candidate_improves_recovery(self):
        r=report(scenario())
        self.assertGreater(r["comparison"]["post_fault_success_delta"],0)
        self.assertTrue(r["comparison"]["candidate_meets_demo_policy"])

    def test_deadline_and_shed_only_distinct_behavior(self):
        s=scenario(deadline=5, attempt_timeout=8)
        raw=simulate(s,POLICIES[0])
        propagated=simulate(s,POLICIES[1])
        self.assertGreater(raw["retries"],propagated["retries"])
        self.assertGreater(simulate(s,POLICIES[2])["stale_shed"],0)

    def test_zero_queue(self):
        s=scenario(queue_limit=0)
        for p in POLICIES:
            self.assertEqual(simulate(s,p)["peak_waiting"],0)

    def test_invalid_scenario(self):
        for changes in [{"ticks":True},{"workers":0},{"arrivals":201},{"fault_end":30},
                        {"deadline":-1},{"min_success":float("nan")},{"queue_limit":10001},
                        {"service_ticks":7},{"foo":"unknown"},{"name":""}]:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    scenario(**changes)

    def test_bound_rejects_excessive_attempts(self):
        with self.assertRaises(ValueError):
            scenario(ticks=2000,arrivals=200,max_retries=8)

    def test_dashboard_escapes_input(self):
        d=dashboard(report(scenario(name='<script>alert(1)</script>')))
        self.assertNotIn('<script>',d)
        self.assertIn('&lt;script&gt;',d)
        self.assertIn("Content-Security-Policy",d)

    def test_compliance_mappings_are_never_certified(self):
        evidence=report(scenario())
        self.assertTrue(all(x["status"]=="supporting_evidence_only" for x in evidence["control_references"]))

    def test_factorial_sweep(self):
        s=scenario()
        r=sweep(s,queue_limits=[0,180],timeouts=[6,8],retries=[0,1])
        self.assertEqual(r["summary"]["cases"],8)
        self.assertEqual(len({x["scenario_sha256"] for x in r["cases"]}),8)
        self.assertEqual(r["summary"]["candidate_passes"],sum(x["comparison"]["candidate_meets_demo_policy"] for x in r["cases"]))
        self.assertEqual(r["study_sha256"],digest({k:v for k,v in r.items() if k!="study_sha256"}))

    def test_invalid_sweep(self):
        for params in [{"queue_limits":[0,0],"timeouts":[8],"retries":[0]},
                       {"queue_limits":list(range(50)),"timeouts":[8],"retries":[0]},
                       {"queue_limits":[],"timeouts":[8],"retries":[0]}]:
            with self.assertRaises(ValueError):
                sweep(scenario(),**params)

class CLITests(unittest.TestCase):
    def run_cli(self,*args):
        return subprocess.run([sys.executable,"-B","-m","resilience_lab",*map(str,args)],cwd=ROOT,capture_output=True,text=True)

    def test_run_verify_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence=Path(tmp)/"evidence.json"
            dashboard_path=Path(tmp)/"dashboard.html"
            r=self.run_cli("run",SCENARIO,"--gate","--json",evidence,"--html",dashboard_path)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertTrue(dashboard_path.is_file())
            self.assertEqual(self.run_cli("verify",evidence).returncode,0)
            evidence.write_text("{}")
            self.assertEqual(self.run_cli("verify",evidence).returncode,1)
            self.assertEqual(self.run_cli("run",OVERLOAD,"--gate").returncode,1)

    def test_atomic_scope_no_overwrite_source(self):
        self.assertEqual(self.run_cli("run",SCENARIO,"--json",SCENARIO).returncode,2)

    def test_sweep_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence=Path(tmp)/"sweep.json"
            result=self.run_cli("sweep",SCENARIO,"--queues",0,180,"--timeouts",6,8,"--retries",0,1,"--json",evidence)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads(evidence.read_text())["summary"]["cases"],8)

if __name__=="__main__":
    unittest.main()
