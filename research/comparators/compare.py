"""Run narrow, deterministic matched queue fixtures against a pinned local comparator.
Usage from repo root: python research/comparators/compare.py ../comparator --json evidence.json
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from resilience_lab.engine import POLICIES, digest
from resilience_lab.graph import GraphScenario, simulate_graph

CASES=Path(__file__).with_name("matched-queue-cases.json")
ADAPTER=Path(__file__).with_name("stability-adapter.mjs")
PIN="9c7a811801037fcee2dc49e6c602af1837ad50f5"

def model_case(case):
    obj={"name":case["id"],"ticks":40,"fault_start":case["fault_start"],
         "fault_end":case["fault_end"],"recovery_window":1,
         "services":[{"name":"worker","workers":case["workers"],"queue_limit":case["queue_limit"],
                      "service_ticks":case["service_ticks"],"slow_service_ticks":case["slow_ticks"],"fail_during_fault":False}],
         "routes":[{"name":"request","path":["worker"],"required":True,"deadline":case["deadline"],
                    "attempt_timeout":case["deadline"],"max_retries":0,"min_success":1,
                    "arrivals":[{"start":t,"end":t+1,"per_tick":count} for t,count in case["bursts"]]}]}
    outcome=simulate_graph(GraphScenario.read(obj),POLICIES[0])
    return {"completed":outcome["successful_requests"],"queue_rejected":outcome["rejected_attempts"],
            "p95":outcome["routes"]["request"]["p95_successful_latency_ticks"]}

def compare(path):
    raw=subprocess.run(["node",str(ADAPTER),str(path.resolve()),str(CASES)],check=True,
                       capture_output=True,text=True,timeout=20)
    comparator=json.loads(raw.stdout)
    if comparator["revision"]!=PIN:
        raise ValueError("unexpected comparator revision")
    fixtures=json.loads(CASES.read_text())
    if [x["id"] for x in fixtures]!=[x["id"] for x in comparator["results"]]:
        raise ValueError("comparator returned inconsistent case list")
    cases=[]
    for c,other in zip(fixtures,comparator["results"]):
        own=model_case(c)
        other_metrics={k:other[k] for k in own}
        status="boundary_not_matched" if c["expected"] is None else (
            "matched" if own==other_metrics==c["expected"] and other["comparable_latency_count"]==other["completed"] else "mismatch")
        cases.append({"id":c["id"],"expected":c["expected"],"secpipe":own,"stability_sim":other_metrics,
                      "stability_sim_timed_out":other["timed_out"],"stability_sim_failed":other["failed"],
                      "stability_sim_successful_latency_observations":other["comparable_latency_count"],"result":status})
    body={"schema_version":1,"classification":"narrow deterministic semantic cross-check; not comparative production performance",
          "comparator":{"repository":"https://github.com/marcbrooker/stability-sim","revision":PIN,"node":comparator["node"]},
          "case_file_sha256":hashlib.sha256(CASES.read_bytes()).hexdigest(),
          "adapter_sha256":hashlib.sha256(ADAPTER.read_bytes()).hexdigest(),
          "cases":cases,"matched_contract_cases":sum(x["expected"] is not None for x in cases),
          "agreement_cases":sum(x["result"]=="matched" for x in cases),
          "limitations":["Only deterministic one-pool cases with no retries or downstream hops are matched.",
                         "Comparator Queue capacity includes in-flight work; SecPipe queue_limit counts waiting work, so comparator capacity is workers + queue_limit.",
                         "Stability Sim timestamps are continuous and event ties use insertion order. The timeout tie is deliberately outside matched contract.",
                         "Late response latency is logged by comparator but excluded from p95 by strict timeout filter. Only cases without deadline ties are compared.",
                         "No benchmark of scalability, speed, breadth, novelty, or empirical fidelity."]}
    return {**body,"evidence_sha256":digest(body)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparator",type=Path)
    parser.add_argument("--json",required=True,type=Path)
    args=parser.parse_args()
    report=compare(args.comparator)
    args.json.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(f'{report["agreement_cases"]}/{report["matched_contract_cases"]} matched contract; boundary case retained.')
    sys.exit(int(report["agreement_cases"]!=report["matched_contract_cases"]))
