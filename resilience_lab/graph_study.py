"""Bounded sensitivity and route-order audit of the synchronous call-path model."""
from __future__ import annotations
from dataclasses import asdict
import json

from .engine import digest, exact
from .graph import GraphScenario, graph_report

STUDY_ENGINE = "resilience_lab/graph-study-0.1.0"
MAX_CASES = 32
MAX_STAGE_VISITS = 1_000_000


def _dimension(value, key, low, high):
    if not isinstance(value, list) or not 1 <= len(value) <= 12:
        raise ValueError(f"{key}: expected 1–12 distinct integer values")
    if any(type(x) is not int or not low <= x <= high for x in value):
        raise ValueError(f"{key}: values must be integers in [{low}, {high}]")
    if len(set(value)) != len(value):
        raise ValueError(f"{key}: values must be distinct")
    return value


def graph_study(s, service, route, workers, rates, reverse_routes):
    """Vary a single shared-pool worker count and a single route's arrival rate.

    Rates replace each traffic segment's existing per-tick rate; segment times are fixed.
    Each configured combination is tested in declared order, optionally in reverse order.
    """
    workers = _dimension(workers, "workers", 1, 500)
    rates = _dimension(rates, "rates", 1, 100)
    if type(reverse_routes) is not bool:
        raise ValueError("reverse_routes must be boolean")
    if service not in {x.name for x in s.services} or route not in {x.name for x in s.routes}:
        raise ValueError("unknown sweep service or route")
    orders = ["declared","reversed"] if reverse_routes else ["declared"]
    if reverse_routes and len(s.routes) < 2:
        raise ValueError("route-order sensitivity requires at least two routes")
    if len(workers)*len(rates)*len(orders)>MAX_CASES:
        raise ValueError("study exceeds 32 cases")
    # Validate and bound the entire experiment before computing any case.
    cases = []
    budget = 0
    for w in workers:
        for rate in rates:
            for order in orders:
                obj = json.loads(json.dumps(asdict(s)))
                for pool in obj["services"]:
                    if pool["name"] == service:
                        pool["workers"] = w
                for path in obj["routes"]:
                    if path["name"] == route:
                        for arrival in path["arrivals"]:
                            arrival["per_tick"] = rate
                if order == "reversed":
                    obj["routes"].reverse()
                scenario = GraphScenario.read(obj)
                budget += sum(sum(x.counts(s.ticks)) * (1+x.max_retries)*len(x.path) for x in scenario.routes)
                if budget > MAX_STAGE_VISITS:
                    raise ValueError("study exceeds bounded stage-visit budget")
                cases.append((w,rate,order,scenario))

    results=[]
    per_route={x.name: [] for x in s.routes}
    for w,rate,order,scenario in cases:
        evidence=graph_report(scenario)
        # Keep all policy/route summaries, but not repeated full time series; hash binds each full report.
        policies={}
        for item in evidence["outcomes"]:
            policies[item["policy"]["name"]] = {
                name: {k:v for k,v in row.items() if k != "series"}
                for name,row in item["routes"].items()
            }
        result = {"workers": w,"rate": rate,"route_order": order,
                  "scenario_sha256": evidence["scenario_sha256"],"report_sha256": evidence["report_sha256"],
                  "gate": evidence["comparison"]["candidate_meets_required_routes"],
                  "policies": policies}
        candidate=policies["deadline_and_shed"]
        for name in per_route:
            per_route[name].append(candidate[name]["post_fault_success_fraction"])
        results.append(result)

    route_summary={}
    for name, values in per_route.items():
        observed=[x for x in values if x is not None]
        route_summary[name]={"observed_cases":len(observed),"missing_cases":len(values)-len(observed),
                             "worst_post_fault_success_fraction":min(observed) if observed else None}
    order_sensitive=0
    if reverse_routes:
        for a,b in zip(results[::2],results[1::2]):
            if a["gate"]!=b["gate"] or any(
                a["policies"][p][name]["post_fault_success_fraction"] != b["policies"][p][name]["post_fault_success_fraction"]
                for p in a["policies"] for name in a["policies"][p]
            ):
                order_sensitive+=1
    body={"schema_version":1,"engine":STUDY_ENGINE,
          "classification":"deterministic parameter and tie-order sensitivity; not statistical inference",
          "scenario":json.loads(json.dumps(asdict(s))),
          "dimensions":{"service":service,"route":route,"workers":workers,"rates":rates,"reverse_routes":reverse_routes},
          "summary":{"cases":len(results),"candidate_passes":sum(x["gate"] for x in results),
                     "order_sensitive_pairs":order_sensitive,"candidate_routes":route_summary},
          "cases":results,
          "limitations":["Declared route order resolves same-tick arrival ties. Observed sensitivity is evidence of model dependence, not a statistical estimate.",
                         "The grid is user-defined, not sampled from a production distribution. Reports omit full series but bind them by recomputable hash.",
                         "No compliance or availability guarantee is established."]}
    return {**body,"study_sha256":digest(body)}


def verify_graph_study(obj):
    try:
        exact(obj, ("schema_version","engine","classification","scenario","dimensions","summary","cases","limitations","study_sha256"))
        exact(obj["dimensions"], ("service","route","workers","rates","reverse_routes"))
        return obj["study_sha256"]==digest({k:v for k,v in obj.items() if k!="study_sha256"}) and obj==graph_study(
            GraphScenario.read(obj["scenario"]), **obj["dimensions"])
    except (ValueError, TypeError, KeyError, OverflowError):
        return False
