"""A bounded discrete-time model of a retrying client and a shared worker pool.

No network, cluster, live workload, or production fault injection is used.
One tick uses this order: completions, new arrivals, retry timers, admission,
then dispatch. All times are integer ticks, not measured real-world latencies.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
import hashlib
import heapq
import json
from typing import Any

MAX_TICKS = 2_000
MAX_ATTEMPTS = 200_000

def digest(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()

def integer(obj, key, low, high):
    value = obj.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key}: expected integer between {low} and {high}")
    return value

def boolean(obj, key):
    value = obj.get(key)
    if type(value) is not bool:
        raise ValueError(f"{key}: expected boolean")
    return value

def exact(obj, expected):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"expected exactly these fields: {', '.join(sorted(expected))}")

@dataclass(frozen=True)
class Scenario:
    name: str
    ticks: int
    arrivals: int
    workers: int
    queue_limit: int
    service_ticks: int
    slow_service_ticks: int
    fault_start: int
    fault_end: int
    deadline: int
    attempt_timeout: int
    max_retries: int
    recovery_window: int
    min_success: float

    @classmethod
    def read(cls, obj):
        exact(obj, cls.__dataclass_fields__)
        name = obj["name"]
        if not isinstance(name, str) or not name.strip() or len(name) > 100:
            raise ValueError("name: expected 1-100 characters")
        ticks = integer(obj, "ticks", 20, MAX_TICKS)
        arrivals = integer(obj, "arrivals", 1, 200)
        workers = integer(obj, "workers", 1, 500)
        queue = integer(obj, "queue_limit", 0, 10_000)
        service = integer(obj, "service_ticks", 1, 100)
        slow = integer(obj, "slow_service_ticks", service, 200)
        start = integer(obj, "fault_start", 1, ticks-2)
        end = integer(obj, "fault_end", start+1, ticks-1)
        deadline = integer(obj, "deadline", 1, 200)
        timeout = integer(obj, "attempt_timeout", 1, 200)
        retries = integer(obj, "max_retries", 0, 8)
        window = integer(obj, "recovery_window", 1, ticks-end)
        threshold = obj["min_success"]
        if type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError("min_success: expected number in (0, 1]")
        if ticks * arrivals * (1+retries) > MAX_ATTEMPTS:
            raise ValueError("scenario exceeds bounded attempt budget")
        return cls(name, ticks, arrivals, workers, queue, service, slow, start,
                   end, deadline, timeout, retries, window, float(threshold))

@dataclass(frozen=True)
class Policy:
    name: str
    propagate_deadline: bool
    shed_stale: bool
    retries_enabled: bool

POLICIES = (
    Policy("baseline", False, False, True),
    Policy("deadline_only", True, False, True),
    Policy("shed_only", False, True, True),
    Policy("deadline_and_shed", True, True, True),
    Policy("no_retries", True, True, False),
)

@dataclass
class Request:
    arrived: int
    deadline: int
    issued: int = 0
    success: int | None = None

@dataclass(frozen=True)
class Attempt:
    request: int
    id: int
    timeout: int

def simulate(s: Scenario, p: Policy) -> dict:
    requests: list[Request] = []
    queue: deque[Attempt] = deque()
    busy: list[tuple[int, int, Attempt]] = []
    timers: list[tuple[int, int, int]] = []
    counts = dict(attempts=0, retries=0, completed_attempts=0, queue_rejected=0,
                  stale_shed=0, stale_completed=0)
    series = []
    peak_queue = 0

    def stale(a: Attempt, now: int) -> bool:
        req = requests[a.request]
        return req.success is not None or now >= a.timeout or now >= req.deadline

    def enqueue(rid: int, now: int):
        req = requests[rid]
        if req.success is not None:
            return
        if p.propagate_deadline and now >= req.deadline:
            return
        if req.issued >= 1 + (s.max_retries if p.retries_enabled else 0):
            return
        req.issued += 1
        counts["attempts"] += 1
        if req.issued > 1:
            counts["retries"] += 1
        attempt = Attempt(rid, counts["attempts"], now+s.attempt_timeout)
        heapq.heappush(timers, (attempt.timeout, attempt.id, rid))
        # Dispatch can use currently idle slots; the waiting queue alone is bounded.
        if len(queue) >= s.queue_limit + max(0, s.workers-len(busy)):
            counts["queue_rejected"] += 1
        else:
            queue.append(attempt)

    # Continue beyond the arrival horizon so every caller has its full deadline.
    for now in range(s.ticks + s.deadline + 1):
        while busy and busy[0][0] <= now:
            _, _, a = heapq.heappop(busy)
            counts["completed_attempts"] += 1
            req = requests[a.request]
            if req.success is None and now <= req.deadline and now <= a.timeout:
                req.success = now
            else:
                counts["stale_completed"] += 1
        if p.shed_stale:
            kept = deque()
            while queue:
                a = queue.popleft()
                if stale(a, now):
                    counts["stale_shed"] += 1
                else:
                    kept.append(a)
            queue = kept
        if now < s.ticks:
            for _ in range(s.arrivals):
                requests.append(Request(now, now+s.deadline))
                enqueue(len(requests)-1, now)
        while timers and timers[0][0] <= now:
            _, _, rid = heapq.heappop(timers)
            enqueue(rid, now)
        while queue and len(busy) < s.workers:
            a = queue.popleft()
            if p.shed_stale and stale(a, now):
                counts["stale_shed"] += 1
                continue
            duration = s.slow_service_ticks if s.fault_start <= now < s.fault_end else s.service_ticks
            heapq.heappush(busy, (now+duration, a.id, a))
        peak_queue = max(peak_queue, len(queue))
        if now < s.ticks:
            series.append({"tick": now, "waiting": len(queue), "busy": len(busy)})

    success_counts = [0] * s.ticks
    latencies = []
    for req in requests:
        if req.success is not None:
            success_counts[req.arrived] += 1
            latencies.append(req.success-req.arrived)
    for row, successes in zip(series, success_counts):
        row["success_fraction"] = successes / s.arrivals
    post = success_counts[s.fault_end:]
    post_success = sum(post)/(len(post)*s.arrivals)
    normal_success = sum(success_counts[:s.fault_start])/(s.fault_start*s.arrivals)
    recovery = None
    # Earliest post-fault window meeting the target at every arrival tick.
    # Not a guarantee that recovery persists outside the modeled window.
    for i in range(s.fault_end, s.ticks-s.recovery_window+1):
        if all(x/s.arrivals >= s.min_success for x in success_counts[i:i+s.recovery_window]):
            recovery = i-s.fault_end
            break
    latencies.sort()
    p95 = latencies[max(0, (95*len(latencies)+99)//100-1)] if latencies else None
    return {"policy": asdict(p), "requests": len(requests),
            "successful_requests": sum(success_counts),
            "success_fraction": sum(success_counts)/len(requests),
            "pre_fault_success_fraction": normal_success,
            "post_fault_success_fraction": post_success,
            "recovery_ticks": recovery, "p95_successful_latency_ticks": p95,
            "peak_waiting": peak_queue, "outstanding_at_end": len(queue)+len(busy),
            **counts, "series": series}

CONTROL_REFERENCES = [
    {"catalog": "NIST CSF 2.0", "control": "PR.IR-03",
     "title": "Infrastructure resilience",
     "evidence": "Compare modeled recovery mechanisms and document their limits.",
     "url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf"},
    {"catalog": "NIST CSF 2.0", "control": "PR.IR-04",
     "title": "Resource capacity",
     "evidence": "Capacity sensitivity study and a persistent-overload negative control.",
     "url": "https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf"},
    {"catalog": "NIST SP 800-53 Rev. 5", "control": "CP-4",
     "title": "Contingency Plan Testing",
     "evidence": "Synthetic recovery exercise, not an operational contingency-plan test.",
     "url": "https://csrc.nist.gov/pubs/sp/800/53/r5/final"},
    {"catalog": "NIST SP 800-53 Rev. 5", "control": "SA-11",
     "title": "Developer Testing and Evaluation",
     "evidence": "Repeatable local model tests; independent assessment and real environment tests absent.",
     "url": "https://csrc.nist.gov/pubs/sp/800/53/r5/final"},
    {"catalog": "NIST SP 800-53 Rev. 5", "control": "SC-5",
     "title": "Denial-of-Service Protection",
     "evidence": "Modeled availability under an incidental slowdown; does not establish protection from attacks.",
     "url": "https://csrc.nist.gov/pubs/sp/800/53/r5/final"},
]

def report(s: Scenario) -> dict:
    outcomes = [simulate(s, p) for p in POLICIES]
    chosen = next(x for x in outcomes if x["policy"]["name"] == "deadline_and_shed")
    base = outcomes[0]
    body = {"schema_version": 1, "engine": "resilience_lab/0.1.0",
            "scenario": asdict(s), "scenario_sha256": digest(asdict(s)),
            "classification": "synthetic simulation; not production or compliance assurance",
            "outcomes": outcomes,
            "comparison": {"reference": "baseline", "candidate": "deadline_and_shed",
                           "post_fault_success_delta": chosen["post_fault_success_fraction"]-base["post_fault_success_fraction"],
                           "candidate_meets_demo_policy": chosen["post_fault_success_fraction"] >= s.min_success and chosen["recovery_ticks"] is not None},
            "control_references": [dict(x, status="supporting_evidence_only") for x in CONTROL_REFERENCES],
            "limitations": ["One fixed-capacity worker pool; no service dependency graph or operator integration.",
                            "Synthetic deterministic workload; no probabilistic uncertainty or external validity established.",
                            "Model does not interrupt active work, only sheds pending stale work.",
                            "A SHA-256 digest detects accidental changes; it is not a signer identity or authentication.",
                            "No certification, accreditation, production SLAs, or regulatory compliance is established."]}
    return {**body, "report_sha256": digest(body)}

def verify(obj: dict) -> bool:
    if not isinstance(obj, dict):
        return False
    try:
        checksum = obj.get("report_sha256")
        body = {k:v for k,v in obj.items() if k != "report_sha256"}
        return checksum == digest(body) and obj == report(Scenario.read(obj["scenario"]))
    except (ValueError, KeyError, TypeError, OverflowError):
        return False
