import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from resilience_lab.engine import POLICIES, digest
from resilience_lab.graph import GraphScenario, simulate_graph, graph_report, verify_graph
from resilience_lab.graph_view import graph_dashboard
from resilience_lab.graph_study import graph_study, verify_graph_study

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples/resilience"

def fixture(name="shared-gateway.json"):
    return json.loads((FIXTURES / name).read_text())

def tiny():
    return {"name": "Tiny hand calculation", "ticks": 10, "fault_start": 5, "fault_end": 6, "recovery_window": 2,
            "services": [{"name": name, "workers": 1, "queue_limit": 0, "service_ticks": n,
                          "slow_service_ticks": n, "fail_during_fault": False}
                         for name, n in [("parent", 2), ("child", 3)]],
            "routes": [{"name": "r", "path": ["parent", "child"], "required": True,
                        "deadline": 6, "attempt_timeout": 6, "max_retries": 0, "min_success": 1.0,
                        "arrivals": [{"start": 0, "end": 1, "per_tick": 1}]}]}

def run(obj, policy=POLICIES[0]):
    return simulate_graph(GraphScenario.read(obj), policy)

class GraphTests(unittest.TestCase):
    def test_hand_calculation(self):
        r = run(tiny())
        self.assertEqual(r["attempts"], 1)
        self.assertEqual(r["successful_requests"], 1)
        self.assertEqual(r["routes"]["r"]["p95_successful_latency_ticks"], 5)
        self.assertEqual(r["services"]["parent"]["worker_ticks"], 5)
        self.assertEqual(r["services"]["parent"]["dependency_held_worker_ticks"], 3)
        self.assertEqual(r["services"]["child"]["worker_ticks"], 3)
        self.assertEqual(r["services"]["child"]["dependency_held_worker_ticks"], 0)

    def test_collateral_failure_and_recovery(self):
        r = graph_report(GraphScenario.read(fixture()))
        a, b = r["outcomes"][0], r["outcomes"][3]
        self.assertEqual(a["routes"]["status"]["post_fault_success_fraction"], 0)
        self.assertGreater(b["routes"]["status"]["post_fault_success_fraction"], .9)
        self.assertGreater(a["services"]["gateway"]["dependency_held_worker_ticks"],
                           b["services"]["gateway"]["dependency_held_worker_ticks"])
        self.assertTrue(r["comparison"]["candidate_meets_required_routes"])

    def test_observation_gap_cannot_pass(self):
        r = graph_report(GraphScenario.read(fixture("shared-gateway-unobserved.json")))
        candidate = r["outcomes"][3]
        self.assertEqual(candidate["routes"]["general"]["post_fault_success_fraction"], 1)
        self.assertIsNone(candidate["routes"]["emergency-status"]["post_fault_success_fraction"])
        self.assertIsNone(candidate["routes"]["emergency-status"]["recovery_ticks"])
        self.assertFalse(r["comparison"]["candidate_meets_required_routes"])

    def test_retries_are_not_unconditionally_bad(self):
        r = graph_report(GraphScenario.read(fixture("transient-error.json")))
        candidate, no_retries = r["outcomes"][3], r["outcomes"][4]
        self.assertEqual(candidate["successful_requests"], 20)
        self.assertEqual(no_retries["successful_requests"], 19)
        self.assertGreater(candidate["dependency_errors"], 0)

    def test_exact_deadline_success(self):
        d = tiny()
        d["routes"][0].update(deadline=5, attempt_timeout=5)
        self.assertEqual(run(d)["successful_requests"], 1)
        d["routes"][0]["deadline"] = 4
        self.assertEqual(run(d)["successful_requests"], 0)

    def test_deadline_propagation_blocks_expired_child_forward(self):
        d=tiny()
        d["routes"][0].update(deadline=2, attempt_timeout=6)
        baseline=run(d,POLICIES[0])
        propagated=run(d,POLICIES[1])
        self.assertEqual(baseline["services"]["child"]["starts"],1)
        self.assertEqual(propagated["services"]["child"]["starts"],0)
        self.assertEqual(propagated["deadline_rejected_attempts"],1)
        self.assertEqual(propagated["services"]["parent"]["worker_ticks"],2)

    def test_child_queue_rejection_releases_parent(self):
        d = tiny()
        d["routes"][0]["arrivals"] = [{"start":0,"end":1,"per_tick":2}]
        d["services"][0]["workers"] = 2
        r = run(d)
        self.assertEqual(r["rejected_attempts"], 1)
        self.assertEqual(r["services"]["child"]["queue_rejected"], 1)
        self.assertEqual(r["services"]["parent"]["worker_ticks"], 7)
        self.assertEqual(r["outstanding_at_end"], 0)

    def test_required_route_pre_fault_window(self):
        d = fixture()
        d["routes"][0]["arrivals"] = [{"start":70,"end":180,"per_tick":1}]
        r = graph_report(GraphScenario.read(d))
        self.assertFalse(r["comparison"]["candidate_meets_required_routes"])
        self.assertIsNone(r["outcomes"][3]["routes"]["registration"]["pre_fault_success_fraction"])

    def test_cycle_across_routes_rejected(self):
        d = tiny()
        d["routes"].append({**d["routes"][0],"name":"other","path":["child","parent"]})
        with self.assertRaisesRegex(ValueError,"acyclic"):
            GraphScenario.read(d)

    def test_strict_validation(self):
        changes = [
            ("ticks", True), ("fault_end", 1001), ("services", []), ("routes", []),
            ("name", ""), ("name", "\x1b[31m"), ("unexpected",1),
        ]
        for key,value in changes:
            with self.subTest(key=key):
                d=tiny(); d[key]=value
                with self.assertRaises(ValueError):
                    GraphScenario.read(d)
        for key,value in [("path", ["unknown"]), ("path", ["parent","parent"]), ("required", 1),
                          ("min_success",float("nan")), ("arrivals",[{"start":0,"end":2,"per_tick":1},{"start":1,"end":3,"per_tick":1}])]:
            with self.subTest(key=key):
                d=tiny(); d["routes"][0][key]=value
                with self.assertRaises(ValueError):
                    GraphScenario.read(d)

    def test_budget_rejection(self):
        d=fixture()
        d.update(ticks=1000)
        d["routes"][0].update(max_retries=5, arrivals=[{"start":0,"end":1000,"per_tick":100}])
        with self.assertRaisesRegex(ValueError,"budget"):
            GraphScenario.read(d)

    def test_deterministic_recompute_tampering(self):
        s=GraphScenario.read(fixture())
        a=graph_report(s)
        self.assertEqual(a,graph_report(s))
        self.assertTrue(verify_graph(json.loads(json.dumps(a))))
        self.assertFalse(verify_graph(None))
        a["outcomes"][0]["successful_requests"]+=1
        self.assertFalse(verify_graph(a))
        a["report_sha256"]=digest({k:v for k,v in a.items() if k!="report_sha256"})
        self.assertFalse(verify_graph(a))

    def test_dashboard_escape_and_no_remote_assets(self):
        d=tiny()
        d["name"]='<script>alert(1)</script>'
        page=graph_dashboard(graph_report(GraphScenario.read(d)))
        self.assertNotIn("<script>",page)
        self.assertIn("&lt;script&gt;",page)
        self.assertIn("Content-Security-Policy",page)
        self.assertIn("Not observed",page)

    def test_conservation_over_small_varied_cases(self):
        rng=random.Random(17)
        for case in range(35):
            d=tiny()
            d["routes"][0].update(deadline=rng.randint(2,8), attempt_timeout=rng.randint(2,8),
                                  max_retries=rng.randint(0,3), arrivals=[{"start":0,"end":10,"per_tick":rng.randint(1,4)}])
            d["routes"].append({**d["routes"][0],"name":"bypass","path":["parent"]})
            for pool in d["services"]:
                pool.update(workers=rng.randint(1,4),queue_limit=rng.randint(0,5),
                            slow_service_ticks=rng.randint(pool["service_ticks"],8),
                            fail_during_fault=bool(rng.randint(0,1)))
            s=GraphScenario.read(d)
            for policy in POLICIES:
                r=simulate_graph(s,policy)
                with self.subTest(case=case,policy=policy.name):
                    self.assertEqual(r["attempts"],r["completed_attempts"]+r["rejected_attempts"]+
                                     r["shed_attempts"]+r["dependency_errors"]+r["deadline_rejected_attempts"]+r["outstanding_at_end"])
                    self.assertEqual(r["attempts"],r["requests"]+r["retries"])
                    self.assertLessEqual(r["attempts"],sum(sum(x.counts(s.ticks))*(1+x.max_retries) for x in s.routes))
                    self.assertLessEqual(r["successful_requests"],r["requests"])
                    for service in s.services:
                        row=r["services"][service.name]
                        self.assertLessEqual(row["peak_waiting"],service.queue_limit)
                        self.assertLessEqual(row["peak_busy"],service.workers)
                        self.assertLessEqual(row["dependency_held_worker_ticks"],row["worker_ticks"])
                        self.assertLessEqual(row["local_completions"],row["starts"])
                        self.assertTrue(all(0<=z["dependency_held"]<=z["busy"]<=service.workers for z in row["series"]))

class StudyTests(unittest.TestCase):
    def test_study_recomputation_and_adverse_cases(self):
        s=GraphScenario.read(fixture())
        result=graph_study(s,"gateway","registration",[12,30,60],[4,6,9],True)
        self.assertEqual(result["summary"]["cases"],18)
        self.assertEqual(result["summary"]["candidate_passes"],11)
        self.assertEqual(result["summary"]["order_sensitive_pairs"],7)
        self.assertEqual(result["summary"]["candidate_routes"]["status"]["worst_post_fault_success_fraction"],0)
        self.assertTrue(verify_graph_study(result))
        result["cases"][0]["gate"]=not result["cases"][0]["gate"]
        result["study_sha256"]=digest({k:v for k,v in result.items() if k!="study_sha256"})
        self.assertFalse(verify_graph_study(result))
        self.assertFalse(verify_graph_study([]))

    def test_study_rejects_invalid_dimensions_before_work(self):
        s=GraphScenario.read(fixture())
        for workers,rates,reverse in [([12,12],[1],False),([[12]],[1],False),
                                      ([True],[1],False),(list(range(1,13)),list(range(1,13)),True),
                                      ([12],[],False),([12],[1],"yes")]:
            with self.subTest(workers=workers,rates=rates):
                with self.assertRaises(ValueError):
                    graph_study(s,"gateway","registration",workers,rates,reverse)
        with self.assertRaises(ValueError):
            graph_study(s,"wrong","registration",[1],[1],False)

class GraphCLI(unittest.TestCase):
    def cli(self,*args):
        return subprocess.run([sys.executable,"-B","-m","resilience_lab",*map(str,args)],cwd=ROOT,capture_output=True,text=True)
    def test_run_verify_and_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            e=Path(tmp)/"graph.json"; h=Path(tmp)/"graph.html"
            scenario=FIXTURES/"shared-gateway.json"
            p=self.cli("graph-run", scenario,"--gate","--json",e,"--html",h)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(self.cli("verify",e).returncode,0)
            self.assertTrue(h.is_file())
            self.assertEqual(self.cli("graph-run",scenario,"--json",scenario).returncode,2)
            self.assertEqual(self.cli("graph-run",FIXTURES/"shared-gateway-unobserved.json","--gate").returncode,1)
            e.write_text("{}")
            self.assertEqual(self.cli("verify",e).returncode,1)
            p=self.cli("graph-study",scenario,"--service","gateway","--route","registration","--workers","12","30",
                       "--rates","4","6","--reverse-routes","--json",e)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(self.cli("verify",e).returncode,0)

if __name__ == "__main__":
    unittest.main()
