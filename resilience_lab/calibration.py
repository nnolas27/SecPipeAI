"""Measure a small isolated local worker pool and test held-out tick predictions.

Only thread scheduling and synthetic sleep are measured; no network or system
traffic is involved. The rule is fixed before trials, and disagreement is kept.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from dataclasses import asdict, dataclass
from statistics import median
from threading import BoundedSemaphore, Event
from time import perf_counter_ns, sleep
import platform

from .engine import POLICIES, digest, exact
from .graph import GraphScenario, simulate_graph

CALIBRATION_ENGINE = "resilience_lab/worker-calibration-0.1.0"
NOMINAL_MS = 12
CALIBRATION_SAMPLES = 12


@dataclass(frozen=True)
class Case:
    name: str
    workers: int
    queue_limit: int
    deadline_ms: int
    schedule_ms: tuple[int, ...]


# Held-out cases are fixed independently of the measured calibration. The
# tight-boundary case is included intentionally, not omitted if it disagrees.
CASES = (
    Case("light", 2, 2, 80, (0, 25, 50, 75)),
    Case("burst-capacity", 2, 2, 80, (0,)*10),
    Case("staggered-overlap", 2, 2, 80, (0,0,4,4,8,8,12,12,17,17)),
    Case("deadline", 2, 4, 30, (0,)*6),
    Case("tight-boundary", 2, 2, 12, (0,0,25,25)),
)


def _work_ns():
    start=perf_counter_ns()
    sleep(NOMINAL_MS/1000)
    return perf_counter_ns()-start


def calibrate():
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lambda:None).result(timeout=2)
        samples=[pool.submit(_work_ns).result(timeout=2) for _ in range(CALIBRATION_SAMPLES)]
    # One fixed nearest-millisecond rule, no fitting to held-out outcomes.
    return samples


def calibrated_ticks(samples):
    if not isinstance(samples,list) or len(samples)!=CALIBRATION_SAMPLES or any(type(x) is not int or not 1<=x<=100_000_000 for x in samples):
        raise ValueError("expected 12 positive local calibration samples under 100 ms")
    # Use half-up on the median to avoid float rounding ambiguity at exact boundaries.
    return max(1,int(median(samples)+500_000)//1_000_000)


def _case_object(case):
    return {**asdict(case),"schedule_ms":list(case.schedule_ms)}


def capture(case):
    """Warm worker slots, then issue the fixed arrival schedule and capture a trace."""
    ready=[Event() for _ in range(case.workers)]
    warmed=Event()
    slots=BoundedSemaphore(case.workers+case.queue_limit)
    rows=[]

    def warm(i):
        ready[i].set()
        if not warmed.wait(3):
            raise RuntimeError("local worker warmup guard expired")

    def work(row, base):
        try:
            row["start_ns"]=perf_counter_ns()-base
            sleep(NOMINAL_MS/1000)
            row["finish_ns"]=perf_counter_ns()-base
        finally:
            slots.release()

    with ThreadPoolExecutor(max_workers=case.workers) as pool:
        jobs=[pool.submit(warm,i) for i in range(case.workers)]
        try:
            if not all(x.wait(2) for x in ready):
                raise RuntimeError("local worker startup guard expired")
        finally:
            warmed.set()
        for job in jobs:
            job.result(timeout=3)
        base=perf_counter_ns()
        jobs=[]
        for scheduled in case.schedule_ms:
            target=base+scheduled*1_000_000
            remaining=(target-perf_counter_ns())/1_000_000_000
            if remaining>0:
                sleep(remaining)
            row={"scheduled_ms":scheduled,"arrival_ns":perf_counter_ns()-base,
                 "admitted":slots.acquire(blocking=False),"start_ns":None,"finish_ns":None}
            rows.append(row)
            if row["admitted"]:
                jobs.append(pool.submit(work,row,base))
        for job in jobs:
            job.result(timeout=2)
    return rows


def _rank95(values):
    return sorted(values)[(95*len(values)+99)//100-1] if values else None


def _validate_trace(case, rows):
    if not isinstance(rows,list) or len(rows)!=len(case.schedule_ms):
        raise ValueError("unexpected trace length")
    last=-1
    for schedule,row in zip(case.schedule_ms,rows):
        exact(row,("scheduled_ms","arrival_ns","admitted","start_ns","finish_ns"))
        if type(row["scheduled_ms"]) is not int or row["scheduled_ms"]!=schedule or type(row["arrival_ns"]) is not int or not last<=row["arrival_ns"]<=300_000_000 or row["arrival_ns"]<0:
            raise ValueError("out-of-range or unordered recorded arrival")
        last=row["arrival_ns"]
        if type(row["admitted"]) is not bool:
            raise ValueError("invalid admission flag")
        start,end=row["start_ns"],row["finish_ns"]
        if row["admitted"]:
            if type(start) is not int or type(end) is not int or not row["arrival_ns"]<=start<=end<=1_000_000_000:
                raise ValueError("invalid admitted chronology")
        elif start is not None or end is not None:
            raise ValueError("rejected work has start or completion")
    return rows


def assess(case, rows, service_ticks):
    _validate_trace(case,rows)
    # Use observed arrivals only, quantized to nearest milliseconds; never
    # use held-out service durations or their admission/completion outcomes as inputs.
    arrivals=Counter((x["arrival_ns"]+500_000)//1_000_000 for x in rows)
    ticks=max(10,max(arrivals)+4)
    obj={"name":case.name,"ticks":ticks,"fault_start":ticks-2,"fault_end":ticks-1,"recovery_window":1,
         "services":[{"name":"worker","workers":case.workers,"queue_limit":case.queue_limit,
                      "service_ticks":service_ticks,"slow_service_ticks":service_ticks,"fail_during_fault":False}],
         "routes":[{"name":"request","path":["worker"],"required":True,"deadline":case.deadline_ms,
                    "attempt_timeout":case.deadline_ms,"max_retries":0,"min_success":1,
                    "arrivals":[{"start":t,"end":t+1,"per_tick":n} for t,n in sorted(arrivals.items())]}]}
    model=simulate_graph(GraphScenario.read(obj),POLICIES[0])
    scores=model["routes"]["request"]
    actual=Counter()
    success_latencies=[]
    actual_rejects=0
    for row in rows:
        if not row["admitted"]:
            actual_rejects+=1
        elif row["finish_ns"]-row["arrival_ns"]<=case.deadline_ms*1_000_000:
            actual[(row["arrival_ns"]+500_000)//1_000_000]+=1
            success_latencies.append(row["finish_ns"]-row["arrival_ns"])
    real_p95=_rank95(success_latencies)
    model_p95=scores["p95_successful_latency_ticks"]
    cohorts=[{"arrival_tick":x["tick"],"arrivals":x["arrivals"],
              "predicted_successes":x["successes"],"measured_successes":actual[x["tick"]]}
             for x in scores["series"] if x["arrivals"]]
    return {"predicted":{"completed":model["successful_requests"],"rejected":model["rejected_attempts"],
                         "p95_success_ms":model_p95},
            "measured":{"completed":len(success_latencies),"rejected":actual_rejects,
                        "p95_success_ms":real_p95/1_000_000 if real_p95 is not None else None},
            "absolute_success_count_error":abs(model["successful_requests"]-len(success_latencies)),
            "absolute_rejection_count_error":abs(model["rejected_attempts"]-actual_rejects),
            "absolute_cohort_count_error":sum(abs(x["predicted_successes"]-x["measured_successes"]) for x in cohorts),
            "absolute_p95_ms_error":abs(model_p95-real_p95/1_000_000) if model_p95 is not None and real_p95 is not None else None,
            "cohorts":cohorts}


def summarize(outcomes):
    p95s=[x["comparison"]["absolute_p95_ms_error"] for x in outcomes if x["comparison"]["absolute_p95_ms_error"] is not None]
    return {"trials":len(outcomes),"requests":sum(len(x["trace"]) for x in outcomes),
            "exact_success_count_trials":sum(x["comparison"]["absolute_success_count_error"]==0 for x in outcomes),
            "exact_rejection_count_trials":sum(x["comparison"]["absolute_rejection_count_error"]==0 for x in outcomes),
            "absolute_success_count_error":sum(x["comparison"]["absolute_success_count_error"] for x in outcomes),
            "absolute_cohort_count_error":sum(x["comparison"]["absolute_cohort_count_error"] for x in outcomes),
            "p95_comparable_trials":len(p95s),"median_absolute_p95_ms_error":median(p95s) if p95s else None,
            "max_absolute_p95_ms_error":max(p95s) if p95s else None}


def body_from(samples,traces,runtime):
    service_ticks=calibrated_ticks(samples)
    if not isinstance(traces,list) or len(traces)!=len(CASES)*3:
        raise ValueError("expected three repeats of every fixed case")
    exact(runtime,("system","machine","python","clock"))
    if runtime["clock"]!="perf_counter_ns monotonic" or any(not isinstance(x,str) or not x.isprintable() or len(x)>100 for x in runtime.values()):
        raise ValueError("invalid runtime description")
    outcomes=[]
    for idx,trace in enumerate(traces):
        case=CASES[idx%len(CASES)]
        outcomes.append({"repeat":idx//len(CASES),"case":_case_object(case),"trace":trace,
                         "comparison":assess(case,trace,service_ticks)})
    return {"schema_version":1,"engine":CALIBRATION_ENGINE,
            "classification":"held-out isolated local synthetic worker timing; not production calibration",
            "runtime":runtime,"calibration":{"nominal_sleep_ms":NOMINAL_MS,"samples_ns":samples,
                "service_ticks_ms":service_ticks,"rule":"nearest millisecond of calibration-only median, half up"},
            "outcomes":outcomes,"summary":summarize(outcomes),
            "limitations":["Only one local executor pool, deterministic intended arrival schedules, no RPCs, retries, fault or network.",
                           "Predictions use held-out observed arrival timing quantized to milliseconds, not held-out service times or completion outcomes.",
                           "Finite local scheduling overhead, timer granularity, tie ordering and runtime variability can create mismatches.",
                           "Absolute errors aggregate a fixed small suite, not a random sample or confidence interval. Noncomparable p95 is not a zero error.",
                           "Check reconstructs predictions and measurement summary from recorded traces, not actual wall-clock observations or authenticity."]}


def calibration_report():
    samples=calibrate()
    traces=[]
    for repeat in range(3):
        for case in CASES:
            traces.append(capture(case))
    body=body_from(samples,traces,{"system":platform.system(),"machine":platform.machine(),
                  "python":platform.python_version(),"clock":"perf_counter_ns monotonic"})
    return {**body,"evidence_sha256":digest(body)}


def verify_calibration(obj):
    try:
        exact(obj,("schema_version","engine","classification","runtime","calibration","outcomes","summary","limitations","evidence_sha256"))
        body=body_from(obj["calibration"]["samples_ns"],[x["trace"] for x in obj["outcomes"]],obj["runtime"])
        return obj=={**body,"evidence_sha256":digest(body)}
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
