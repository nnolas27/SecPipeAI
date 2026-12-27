"""Factorial, deterministic sensitivity study over explicitly chosen parameters."""
from dataclasses import asdict
from itertools import product
from .engine import Scenario, report, digest

def sweep(scenario, *, queue_limits, timeouts, retries):
    dimensions = (queue_limits, timeouts, retries)
    cases = 1
    for values in dimensions:
        if not values or len(set(values)) != len(values):
            raise ValueError("each sweep dimension must contain distinct values")
        cases *= len(values)
    if cases > 48 or cases * scenario.ticks * scenario.arrivals * (1+max(retries)) > 500_000:
        raise ValueError("sweep exceeds bounded experiment budget")
    results = []
    for q,t,r in product(*dimensions):
        changed = Scenario.read({**asdict(scenario),"queue_limit":q,"attempt_timeout":t,"max_retries":r})
        evidence = report(changed)
        rows=[]
        for x in evidence["outcomes"]:
            rows.append({k:v for k,v in x.items() if k != "series"})
        results.append({"scenario":asdict(changed),"scenario_sha256":evidence["scenario_sha256"],
                       "report_sha256":evidence["report_sha256"],"comparison":evidence["comparison"],
                       "outcomes":rows})
    summary = {"candidate_passes":sum(x["comparison"]["candidate_meets_demo_policy"] for x in results),
               "candidate_worse_than_baseline":sum(x["comparison"]["post_fault_success_delta"] < 0 for x in results),
               "candidate_better_than_baseline":sum(x["comparison"]["post_fault_success_delta"] > 0 for x in results),
               "cases":cases}
    body = {"schema_version":1,"analysis":"deterministic sensitivity analysis; not statistical inference",
            "baseline_scenario":asdict(scenario),"dimensions":{"queue_limit":list(queue_limits),"attempt_timeout":list(timeouts),"max_retries":list(retries)},
            "summary":summary,"cases":results}
    return {**body,"study_sha256":digest(body)}
