"""Bounded synchronous call-path model with shared service worker pools.

This is an offline discrete-time model, not an experiment against a live system.
Upstream workers remain occupied until a downstream call returns or is rejected.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import heapq
import json
from re import fullmatch

from .engine import CONTROL_REFERENCES, POLICIES, boolean, digest, exact, integer

GRAPH_ENGINE = "resilience_lab/graph-0.1.0"
MAX_STAGE_VISITS = 160_000


def identifier(value):
    if not isinstance(value, str) or not fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,39}", value):
        raise ValueError("identifier must start with a letter and have at most 40 ASCII letters, digits, underscores or hyphens")
    return value


@dataclass(frozen=True)
class Service:
    name: str
    workers: int
    queue_limit: int
    service_ticks: int
    slow_service_ticks: int
    fail_during_fault: bool

    @classmethod
    def read(cls, obj):
        exact(obj, cls.__dataclass_fields__)
        normal = integer(obj, "service_ticks", 1, 100)
        return cls(identifier(obj["name"]), integer(obj, "workers", 1, 500),
                   integer(obj, "queue_limit", 0, 1000), normal,
                   integer(obj, "slow_service_ticks", normal, 200),
                   boolean(obj, "fail_during_fault"))


@dataclass(frozen=True)
class Traffic:
    start: int
    end: int
    per_tick: int


@dataclass(frozen=True)
class Route:
    name: str
    path: tuple[str, ...]
    required: bool
    deadline: int
    attempt_timeout: int
    max_retries: int
    min_success: float
    arrivals: tuple[Traffic, ...]

    @classmethod
    def read(cls, obj, ticks, service_names):
        exact(obj, cls.__dataclass_fields__)
        path = obj["path"]
        if not isinstance(path, list) or not 1 <= len(path) <= 8:
            raise ValueError("path: expected 1–8 service identifiers")
        path = tuple(identifier(x) for x in path)
        if len(set(path)) != len(path) or not set(path) <= service_names:
            raise ValueError("path contains a repeated or unknown service")
        threshold = obj["min_success"]
        if type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError("min_success: expected number in (0, 1]")
        segments = obj["arrivals"]
        if not isinstance(segments, list) or not 1 <= len(segments) <= 64:
            raise ValueError("arrivals: expected 1–64 ordered segments")
        arrivals = []
        for row in segments:
            exact(row, Traffic.__dataclass_fields__)
            start = integer(row, "start", 0, ticks - 1)
            end = integer(row, "end", start + 1, ticks)
            if arrivals and start < arrivals[-1].end:
                raise ValueError("arrival segments must be sorted and nonoverlapping")
            arrivals.append(Traffic(start, end, integer(row, "per_tick", 1, 100)))
        return cls(identifier(obj["name"]), path, boolean(obj, "required"),
                   integer(obj, "deadline", 1, 200),
                   integer(obj, "attempt_timeout", 1, 200),
                   integer(obj, "max_retries", 0, 5), float(threshold), tuple(arrivals))

    def counts(self, ticks):
        result = [0] * ticks
        for segment in self.arrivals:
            result[segment.start:segment.end] = [segment.per_tick] * (segment.end - segment.start)
        return result


@dataclass(frozen=True)
class GraphScenario:
    name: str
    ticks: int
    fault_start: int
    fault_end: int
    recovery_window: int
    services: tuple[Service, ...]
    routes: tuple[Route, ...]

    @classmethod
    def read(cls, obj):
        exact(obj, cls.__dataclass_fields__)
        name = obj["name"]
        if not isinstance(name, str) or not name.strip() or len(name) > 100 or not name.isprintable():
            raise ValueError("name: expected 1–100 printable characters")
        ticks = integer(obj, "ticks", 8, 1000)
        start = integer(obj, "fault_start", 1, ticks - 2)
        end = integer(obj, "fault_end", start + 1, ticks - 1)
        window = integer(obj, "recovery_window", 1, ticks - end)
        raw_services, raw_routes = obj["services"], obj["routes"]
        if not isinstance(raw_services, list) or not 1 <= len(raw_services) <= 16:
            raise ValueError("expected 1–16 services")
        if not isinstance(raw_routes, list) or not 1 <= len(raw_routes) <= 8:
            raise ValueError("expected 1–8 routes")
        services = tuple(Service.read(x) for x in raw_services)
        names = {x.name for x in services}
        if len(names) != len(services):
            raise ValueError("duplicate service name")
        routes = tuple(Route.read(x, ticks, names) for x in raw_routes)
        if len({x.name for x in routes}) != len(routes) or not any(x.required for x in routes):
            raise ValueError("route names must be unique and at least one route required")
        # Reject dependency cycles (including cycles formed across distinct paths).
        edges = {name: set() for name in names}
        for route in routes:
            for left, right in zip(route.path, route.path[1:]):
                edges[left].add(right)
        visiting, visited = set(), set()

        def visit(node):
            if node in visiting:
                raise ValueError("call graph must be acyclic")
            if node not in visited:
                visiting.add(node)
                for child in sorted(edges[node]):
                    visit(child)
                visiting.remove(node)
                visited.add(node)

        for node in sorted(names):
            visit(node)
        budget = sum(sum(route.counts(ticks)) * (1 + route.max_retries) * len(route.path) for route in routes)
        if budget > MAX_STAGE_VISITS:
            raise ValueError("scenario exceeds bounded stage-visit budget")
        return cls(name, ticks, start, end, window, services, routes)


@dataclass
class Request:
    route: int
    arrived: int
    deadline: int
    issued: int = 0
    success: int | None = None


@dataclass
class Attempt:
    request: int
    expires: int
    held: list[str] = field(default_factory=list)
    terminal: bool = False


@dataclass
class Pool:
    config: Service
    waiting: deque = field(default_factory=deque)
    busy: int = 0
    local_running: int = 0
    starts: int = 0
    local_completions: int = 0
    rejects: int = 0
    stale_shed: int = 0
    fault_errors: int = 0
    deadline_rejected: int = 0
    peak_busy: int = 0
    peak_waiting: int = 0
    held_for_dependency_ticks: int = 0
    worker_ticks: int = 0


def simulate_graph(s: GraphScenario, p) -> dict:
    """Terminal completions, stale cleanup, downstream forwards, arrivals, retries, dispatch.

    A call path is a sequence of synchronous RPC-like stages, not fan-out.
    Retrying is a single front-door operation. A fault is a local service-time
    change, optionally a deterministic error, selected at dispatch.
    """
    pools = {x.name: Pool(x) for x in s.services}
    requests: list[Request] = []
    attempts: list[Attempt] = []
    completions = []
    timers = []
    arrivals = [r.counts(s.ticks) for r in s.routes]
    counts = dict(attempts=0, retries=0, completed_attempts=0, stale_completed=0,
                  rejected_attempts=0, shed_attempts=0, dependency_errors=0, deadline_rejected_attempts=0)

    def stale(aid, now):
        a = attempts[aid]
        req = requests[a.request]
        return req.success is not None or now >= req.deadline or now >= a.expires

    def finish(aid, now, reason):
        a = attempts[aid]
        if a.terminal:
            raise RuntimeError("attempt finished twice")
        a.terminal = True
        for name in a.held:
            pools[name].busy -= 1
        a.held.clear()
        if reason == "complete":
            counts["completed_attempts"] += 1
            req = requests[a.request]
            if req.success is None and now <= req.deadline and now <= a.expires:
                req.success = now
            else:
                counts["stale_completed"] += 1
        else:
            counts[reason] += 1

    def enqueue(aid, stage, now):
        a = attempts[aid]
        route = s.routes[requests[a.request].route]
        pool = pools[route.path[stage]]
        if p.propagate_deadline and now >= requests[a.request].deadline:
            pool.deadline_rejected += 1
            finish(aid, now, "deadline_rejected_attempts")
        elif p.shed_stale and stale(aid, now):
            pool.stale_shed += 1
            finish(aid, now, "shed_attempts")
        elif len(pool.waiting) >= pool.config.queue_limit + pool.config.workers - pool.busy:
            pool.rejects += 1
            finish(aid, now, "rejected_attempts")
        else:
            pool.waiting.append((aid, stage))

    def issue(rid, now):
        req = requests[rid]
        route = s.routes[req.route]
        if req.success is not None or (p.propagate_deadline and now >= req.deadline):
            return
        if req.issued >= 1 + (route.max_retries if p.retries_enabled else 0):
            return
        req.issued += 1
        counts["attempts"] += 1
        counts["retries"] += int(req.issued > 1)
        aid = len(attempts)
        attempts.append(Attempt(rid, now + route.attempt_timeout))
        heapq.heappush(timers, (now + route.attempt_timeout, aid, rid))
        enqueue(aid, 0, now)

    series = {name: [] for name in pools}
    # Allow all admitted arrival cohorts their full scoring deadlines.
    horizon = s.ticks + max(x.deadline for x in s.routes)
    for now in range(horizon + 1):
        forwards = []
        while completions and completions[0][0] <= now:
            _, aid, stage, error = heapq.heappop(completions)
            a = attempts[aid]
            route = s.routes[requests[a.request].route]
            pool = pools[route.path[stage]]
            pool.local_running -= 1
            pool.local_completions += 1
            if error:
                pool.fault_errors += 1
                finish(aid, now, "dependency_errors")
            elif stage == len(route.path) - 1:
                finish(aid, now, "complete")
            else:
                # Worker remains held while the next service queues and works.
                forwards.append((aid, stage + 1))

        if p.shed_stale:
            for pool in pools.values():
                kept = deque()
                while pool.waiting:
                    aid, stage = pool.waiting.popleft()
                    if stale(aid, now):
                        pool.stale_shed += 1
                        finish(aid, now, "shed_attempts")
                    else:
                        kept.append((aid, stage))
                pool.waiting = kept

        # All terminal releases are applied before any downstream admission.
        for aid, stage in forwards:
            enqueue(aid, stage, now)

        if now < s.ticks:
            for ri, route in enumerate(s.routes):
                for _ in range(arrivals[ri][now]):
                    requests.append(Request(ri, now, now + route.deadline))
                    issue(len(requests) - 1, now)

        while timers and timers[0][0] <= now:
            _, _, rid = heapq.heappop(timers)
            issue(rid, now)

        for name, pool in pools.items():
            conf = pool.config
            while pool.waiting and pool.busy < conf.workers:
                aid, stage = pool.waiting.popleft()
                if p.shed_stale and stale(aid, now):
                    pool.stale_shed += 1
                    finish(aid, now, "shed_attempts")
                    continue
                fault = s.fault_start <= now < s.fault_end
                duration = conf.slow_service_ticks if fault else conf.service_ticks
                attempts[aid].held.append(name)
                pool.busy += 1
                pool.local_running += 1
                pool.starts += 1
                heapq.heappush(completions, (now + duration, aid, stage, fault and conf.fail_during_fault))

        for name, pool in pools.items():
            # Queue capacity is measured after assigning currently idle workers.
            pool.peak_busy = max(pool.peak_busy, pool.busy)
            pool.peak_waiting = max(pool.peak_waiting, len(pool.waiting))
            if now < s.ticks:
                pool.worker_ticks += pool.busy
                pool.held_for_dependency_ticks += pool.busy - pool.local_running
                series[name].append({"tick": now, "busy": pool.busy, "waiting": len(pool.waiting),
                                     "dependency_held": pool.busy - pool.local_running})

    successes = [[0] * s.ticks for _ in s.routes]
    latencies = [[] for _ in s.routes]
    for req in requests:
        if req.success is not None:
            successes[req.route][req.arrived] += 1
            latencies[req.route].append(req.success - req.arrived)

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    route_metrics = {}
    for ri, route in enumerate(s.routes):
        a, x = arrivals[ri], successes[ri]
        post = ratio(sum(x[s.fault_end:]), sum(a[s.fault_end:]))
        pre = ratio(sum(x[:s.fault_start]), sum(a[:s.fault_start]))
        scores = [ratio(good, count) for good, count in zip(x, a)]
        recovery = None
        for i in range(s.fault_end, s.ticks - s.recovery_window + 1):
            # An empty cohort is absence of observation, never a successful cohort.
            if all(score is not None and score >= route.min_success
                   for score in scores[i:i+s.recovery_window]):
                recovery = i - s.fault_end
                break
        values = sorted(latencies[ri])
        route_metrics[route.name] = {
            "required": route.required, "requests": sum(a), "successful_requests": sum(x),
            "pre_fault_success_fraction": pre, "post_fault_success_fraction": post,
            "p95_successful_latency_ticks": values[(95 * len(values) + 99) // 100 - 1] if values else None,
            "recovery_ticks": recovery,
            "meets_required_window": pre is not None and post is not None and pre >= route.min_success
                                     and post >= route.min_success and recovery is not None,
            "series": [{"tick": i, "arrivals": n, "successes": x[i], "success_fraction": scores[i]}
                       for i, n in enumerate(a)],
        }

    return {"policy": asdict(p), "requests": len(requests),
            "successful_requests": sum(sum(x) for x in successes),
            "outstanding_at_end": sum(not a.terminal for a in attempts),
            **counts, "routes": route_metrics,
            "services": {name: {"starts": pool.starts, "local_completions": pool.local_completions,
                                "queue_rejected": pool.rejects, "stale_shed": pool.stale_shed,
                                "fault_errors": pool.fault_errors, "deadline_rejected": pool.deadline_rejected,
                                "peak_busy": pool.peak_busy,
                                "peak_waiting": pool.peak_waiting, "worker_ticks": pool.worker_ticks,
                                "dependency_held_worker_ticks": pool.held_for_dependency_ticks,
                                "series": series[name]} for name, pool in pools.items()}}


def graph_report(s):
    scenario = json.loads(json.dumps(asdict(s)))
    outcomes = [simulate_graph(s, p) for p in POLICIES]
    chosen = next(x for x in outcomes if x["policy"]["name"] == "deadline_and_shed")
    base = outcomes[0]
    comparison = {}
    for route in s.routes:
        a = base["routes"][route.name]["post_fault_success_fraction"]
        b = chosen["routes"][route.name]["post_fault_success_fraction"]
        comparison[route.name] = {"post_fault_success_delta": b - a if a is not None and b is not None else None,
                                  "candidate_meets_required_window": chosen["routes"][route.name]["meets_required_window"]}
    body = {
        "schema_version": 1, "engine": GRAPH_ENGINE, "scenario": scenario,
        "scenario_sha256": digest(scenario), "classification": "synthetic call-path simulation; not operational or compliance assurance",
        "outcomes": outcomes, "comparison": {"reference": "baseline", "candidate": "deadline_and_shed",
            "routes": comparison, "candidate_meets_required_routes": all(comparison[r.name]["candidate_meets_required_window"]
                                                                          for r in s.routes if r.required)},
        "control_references": [dict(x, status="supporting_evidence_only") for x in CONTROL_REFERENCES],
        "limitations": ["Acyclic synchronous paths; no parallel fan-out, cache, replica topology, or dynamic autoscaling.",
                        "Deterministic integer-tick workload; no real latency measurements or external validity established.",
                        "Time-based single-layer retries only; errors are not retried immediately. Propagation stops expired new retries and downstream forwards, but does not cancel already queued work.",
                        "Shedding removes stale pending work, not running local computation. A parent blocked on a shed child is released.",
                        "Recovery is a cohort-derived observation; no guarantee beyond the horizon.",
                        "Empty cohorts are unobserved. The gate covers every required route separately, not just aggregate traffic.",
                        "No security certification, real-world SLA, compliance determination, or deployment recommendation."],
    }
    return {**body, "report_sha256": digest(body)}


def verify_graph(obj):
    if not isinstance(obj, dict):
        return False
    try:
        body = {k: v for k, v in obj.items() if k != "report_sha256"}
        return obj.get("report_sha256") == digest(body) and obj == graph_report(GraphScenario.read(obj["scenario"]))
    except (ValueError, KeyError, TypeError, OverflowError):
        return False
