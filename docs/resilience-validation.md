# Bounded independent and empirical checks

This report documents two exploratory validation passes, not production performance or certification. The external comparator is a separate project, not affiliated with this repository.

## 1. Matched deterministic queue cross-check

[Stability Sim](https://github.com/marcbrooker/stability-sim) by Marc Brooker is a direct prior-art tool for distributed system behavior and metastable overload. It implements a seeded discrete-event engine, workload patterns, failure schedules, queue ordering, and retry policies. Its scope is broader than the subset evaluated here. We executed its original engine at public revision [9c7a811801037fcee2dc49e6c602af1837ad50f5](https://github.com/marcbrooker/stability-sim/tree/9c7a811801037fcee2dc49e6c602af1837ad50f5) without modifying it. The adapter uses the exposed simulation component APIs with Node 24 built-in TypeScript support, no browser or dependency installation. No upstream source code was copied into this repository.

Before comparing the engines, we defined six cases with hand-calculated expected values and one explicit deadline-tie boundary probe. The matched contract is a single FIFO queue and worker pool, constant integer service time (with one dispatch-time slowdown scenario), fixed burst schedules, no retries, no exact timeout-completion ties. Stability Sim's queue capacity is total queued plus in-flight work, so its maxCapacity is the SecPipe worker count plus waiting-queue limit. We use client completion counts, queue rejects, and nearest-rank p95 of successful logical requests. The comparator can record a late response's latency even after timeout, so the adapter includes only strictly pre-timeout latency observations and checks that their count equals completed requests on matched cases.

| Input case | Completion count | Queue rejects | p95 successful latency |
|---|---:|---:|---:|
| Healthy burst | 4 | 0 | 4 |
| Zero queue | 2 | 3 | 2 |
| Bounded backlog | 6 | 4 | 6 |
| Deadline-limited | 4 | 0 | 4 |
| Staggered bursts | 4 | 0 | 5 |
| Dispatch slowdown | 6 | 0 | 9 |

Both engines and hand calculations agree on all 18 matched metric values across the six cases. Units are synthetic model time: the mapped comparator second corresponds to one SecPipe tick only in this experimental contract, not physical elapsed time.

The **boundary probe does not agree**: a one-worker, one-request case with service duration equal to deadline/timeout produces one success in SecPipe and zero in Stability Sim. SecPipe processes completions first and accepts a response precisely at the deadline; in this comparator event schedule the timeout event resolves before the response. The boundary is reported, not excluded from the evidence file. The matched subset intentionally does not compare retry amplification or synchronous shared upstream blocking, because the source components have different retry timing and call/queue semantics. This is a narrow semantic cross-check, not a claim of equivalence, superior speed, feature exclusivity, or whole-graph accuracy.

[Case definitions](../research/comparators/matched-queue-cases.json) · [Adapter](../research/comparators/stability-adapter.mjs) · [Actual comparison evidence](../research/comparators/matched-queue-evidence.json)

### Reproduce independently

Review the separately licensed comparator source before executing any third-party code. Clone it to a separate local folder, check out the exact revision above, and keep it clean (the adapter refuses any other revision or a dirty checkout). With Python 3.11+ and Node 24+, from this repository's root:

```sh
python research/comparators/compare.py /path/to/stability-sim --json comparison.json
```

The fixture, adapter and resulting artifact hashes bind what was evaluated. CI checks the archived artifact, recalculates SecPipe outcomes and matches hand-calculated expectations without fetching/execing third-party code; the command above independently re-runs the comparator. Reproduction may require resolving upstream code availability. No guarantee that later comparator revisions have identical behavior.

## 2. Held-out local worker trace calibration

The [worker-pool latch experiment](resilience-graph.md) demonstrated the mechanism of shared worker blocking. This second experiment tests quantitative predictions on a carefully limited, no-network local executor; it does not model multi-service queues or production RPCs.

**Fixed protocol:** for each complete run, 12 calibration-only serial nominal 12ms sleep samples, rounded median duration to nearest integer milliseconds (half-up), then 15 held-out worker traces across five fixed cases repeated three times. The cases include lightly loaded, bounded burst, staggered burst, 30ms deadlines, and intentionally tight 12ms deadlines. All cases use a local warmed Python thread pool with bounded admission and no retry. The simulator's inputs are fixed worker count, queue bound and deadline, the calibration median, and the held-out observed arrival times rounded to milliseconds; it does not use held-out service durations or measured admission and completion outcomes as input. Each trace retains relative arrival/start/finish times and admission (no hostname, traffic content or private data). Calibration and measurement artifact integrity is independently recomputable from its inputs; wall-clock observations themselves cannot be authenticated or rerun by a digest.

Two complete runs on a Linux cloud workspace produced a 12ms calibration in both:

| Metric | Run A | Run B |
|---|---:|---:|
| Held-out trials / logical requests | 15 / 102 | 15 / 102 |
| Exact rejection-count trials | 15/15 | 15/15 |
| Exact success-count trials | 12/15 | 12/15 |
| Absolute success-count error (sum) | 12 | 12 |
| Absolute per-arrival-cohort success-count error (sum) | 22 | 24 |
| Comparable successful p95 trials | 12/15 | 12/15 |
| Median absolute p95 error | 0.717ms | 1.306ms |
| Maximum absolute p95 error | 3.600ms | 3.508ms |

**Adverse result:** every 12ms tight-boundary trial predicts four successes but measures no successful request, because local overhead takes elapsed time beyond the deadline. These six disagreements across the two runs are not filtered out or relabeled as success. Successful p95 is unobserved in those measured trials; we report no error estimate for an unobserved p95 and state the comparable denominator. Because the model uses observed arrival times, this is a conditional retrospective prediction, not a prospective load forecast. The experiment tests one simple pool, synthetic sleep times, a small fixed suite and one cloud runtime; aggregate errors are not statistical confidence intervals. Quantization, scheduler delays and FIFO tie semantics matter.

[Run A raw relative traces and predictions](../examples/resilience/evidence/held-out-worker-calibration.json) · [Run B raw traces](../examples/resilience/evidence/held-out-worker-calibration-repeat.json)

### Recreate and verify locally

```sh
python -m resilience_lab calibrate-local --json local-calibration.json
python -m resilience_lab check-calibration local-calibration.json
```

Different runtimes may produce different errors. The checker reconstructs the fixed protocol's predicted outputs and recomputes measurement summaries and artifact digest from the saved relative timestamps; it does not prove the provenance of measurements. CI only verifies the frozen traces and structural invariants, not a wall-clock accuracy threshold. If the host is unusually slow, timing bounds cause the experiment to abort explicitly; incomplete traces are not counted as successful runs.

**Research decision:** do not use integer-tick success as a policy certificate near an exact deadline. The next validation milestone is held-out isolated RPC dependency traces with calibrated variability, uncertainty bands, and a conservative abstention rule around timing boundaries, followed by independent comparative review. Scope and empirical limitations remain explicit; no adoption, university partnership, regulatory authorization, or compliance outcome has been established.
