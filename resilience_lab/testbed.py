"""A local, network-free thread-pool experiment for the shared-worker mechanism.

Unlike the deterministic simulations, this measures actual local thread scheduling.
The downstream hold is an explicit synchronization latch, not an external fault.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import platform
from statistics import median
from threading import Event
from time import perf_counter_ns, sleep

from .engine import digest, exact

MEASUREMENT_ENGINE = "resilience_lab/local-worker-testbed-0.1.0"


def trial(mode, observe_ms):
    if mode not in ("shared", "bulkhead"):
        raise ValueError("unknown testbed mode")
    release = Event()
    downstream_arrivals = [Event(), Event()]
    status_times = []

    def downstream(i):
        downstream_arrivals[i].set()
        if not release.wait(4.0):
            raise RuntimeError("local synchronization guard expired")

    def registration(i, backend):
        # Synchronous nested executor call: this upstream thread stays occupied.
        backend.submit(downstream, i).result(timeout=5.0)

    def status():
        status_times.append(perf_counter_ns())

    with ThreadPoolExecutor(max_workers=2) as backend, ThreadPoolExecutor(max_workers=2) as gateway:
        extra = ThreadPoolExecutor(max_workers=1) if mode == "bulkhead" else None
        try:
            registrations = [gateway.submit(registration,i,backend) for i in range(2)]
            # Arrival acknowledgements prove both upstream slots are occupied
            # and both downstream calls are blocked on the explicit latch.
            if not all(x.wait(2.0) for x in downstream_arrivals):
                raise RuntimeError("local worker start guard expired")
            executor = extra if extra is not None else gateway
            submitted = perf_counter_ns()
            probe = executor.submit(status)
            # Use the same configured hold window in both conditions.
            target = submitted + observe_ms*1_000_000
            remaining = (target-perf_counter_ns())/1_000_000_000
            if remaining>0:
                sleep(remaining)
            released = perf_counter_ns()
            release.set()
            for job in registrations:
                job.result(timeout=5.0)
            probe.result(timeout=2.0)
            started = status_times[0]
            return {"mode": mode, "upstream_slots": 2, "confirmed_held_workers": 2,
                    "status_started_before_release": started < released,
                    "status_start_delay_ns": started-submitted,
                    "observed_hold_ns": released-submitted}
        finally:
            # Unblock registration even on errors; never leave tasks hanging.
            release.set()
            if extra is not None:
                extra.shutdown(wait=True)


def summarize(rows):
    groups={}
    for mode in ("shared","bulkhead"):
        sub=[x for x in rows if x["mode"]==mode]
        delays=[x["status_start_delay_ns"] for x in sub]
        holds=[x["observed_hold_ns"] for x in sub]
        groups[mode]={"trials":len(sub),"started_before_release":sum(x["status_started_before_release"] for x in sub),
                      "median_start_delay_ns":median(delays),"min_start_delay_ns":min(delays),
                      "max_start_delay_ns":max(delays),"median_hold_ns":median(holds)}
    # A delayed bulkhead can reflect scheduler conditions. Such a result is not
    # silently discarded or treated as evidence of a successful intervention.
    return {"groups":groups,
            "expected_mechanism_observed_in_all_trials":
              groups["shared"]["started_before_release"]==0 and
              groups["bulkhead"]["started_before_release"]==groups["bulkhead"]["trials"]}


def measure(trials, observe_ms):
    if type(trials) is not int or not 1 <= trials <= 20:
        raise ValueError("trials: expected integer between 1 and 20")
    if type(observe_ms) is not int or not 20 <= observe_ms <= 500:
        raise ValueError("observe_ms: expected integer between 20 and 500")
    if trials*observe_ms>5000:
        raise ValueError("configured hold budget exceeds five seconds per condition")
    rows=[]
    for i in range(trials):
        # Alternate the order to limit a trivial environment warmup confound.
        order=("shared","bulkhead") if i%2==0 else ("bulkhead","shared")
        for mode in order:
            rows.append(trial(mode,observe_ms))
    body={"schema_version":1,"engine":MEASUREMENT_ENGINE,
          "classification":"local controlled thread-pool measurement; not production workload or model calibration",
          "parameters":{"trials_per_condition":trials,"observe_ms":observe_ms},
          "runtime":{"python":platform.python_version(),"system":platform.system(),"machine":platform.machine(),
                     "clock":"perf_counter_ns monotonic"},
          "trials":rows,"summary":summarize(rows),
          "limitations":["Only two synchronized upstream workers and one status probe; no network, real service, production traffic or external fault.",
                         "The latch deliberately retains downstream work. No quantitative calibration to the tick simulator is established.",
                         "Thread creation, operating-system scheduling and timing overhead influence measured delays; these are not service latency percentiles.",
                         "A digest can detect changes and summary inconsistency; it cannot establish authenticity or rerun wall-clock timings.",
                         "No organizational availability, compliance, certification or independent adoption claim."]}
    return {**body,"measurement_sha256":digest(body)}


def check_measurement(obj):
    """Check internal structure/hash/summary, not authenticity or external validity."""
    try:
        exact(obj,("schema_version","engine","classification","parameters","runtime","trials","summary","limitations","measurement_sha256"))
        if obj["schema_version"]!=1 or obj["engine"]!=MEASUREMENT_ENGINE:
            return False
        exact(obj["parameters"],("trials_per_condition","observe_ms"))
        n, ms=obj["parameters"]["trials_per_condition"],obj["parameters"]["observe_ms"]
        if type(n) is not int or type(ms) is not int or not 1<=n<=20 or not 20<=ms<=500 or n*ms>5000:
            return False
        rows=obj["trials"]
        if not isinstance(rows,list) or len(rows)!=2*n:
            return False
        for i,row in enumerate(rows):
            exact(row,("mode","upstream_slots","confirmed_held_workers","status_started_before_release","status_start_delay_ns","observed_hold_ns"))
            expected=("shared","bulkhead") if (i//2)%2==0 else ("bulkhead","shared")
            if row["mode"]!=expected[i%2] or row["upstream_slots"]!=2 or row["confirmed_held_workers"]!=2:
                return False
            d,h=row["status_start_delay_ns"],row["observed_hold_ns"]
            if type(d) is not int or type(h) is not int or d<0 or h<0 or type(row["status_started_before_release"]) is not bool:
                return False
            if row["status_started_before_release"]!=(d<h):
                return False
            if row["mode"]=="shared" and row["status_started_before_release"]:
                # Such a row contradicts the confirmed worker/latch occupancy invariant.
                return False
        return obj["summary"]==summarize(rows) and obj["measurement_sha256"]==digest({k:v for k,v in obj.items() if k!="measurement_sha256"})
    except (TypeError, ValueError, KeyError, OverflowError):
        return False
