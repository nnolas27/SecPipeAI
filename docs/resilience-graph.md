# SecPipeAI call-path resilience assurance

**Experimental offline model.** This extension adds a bounded acyclic graph of finite worker pools, synchronous call paths and variable arrival schedules to the original single-queue resilience lab. It is not a digital twin, a penetration tool, an operational audit, or a compliance certification.

## Problem and hypothesis

A front-door service can hold a worker while it waits on a downstream dependency. A slowdown on just one path can therefore consume shared upstream capacity and starve a different path whose own dependency remains healthy. A retry with an already-expired caller deadline may contribute work that cannot produce a useful result. An aggregate success metric can also conceal failures or missing observations for a relatively infrequently used but required route.

The model tests these mechanisms with identical deterministic arrivals across five policies, provides route-level and service-level measurements, and only passes the demonstration gate when **every declared required route** meets its stated pre- and post-fault threshold and a recovery window is observed. It does not assert that policy changes always help.

### Prior work and boundaries

- [Google SRE, Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/) explains queue limits, retry amplification, deadline propagation and cancellation across dependent calls. These are established engineering mechanisms, not inventions claimed by this project.
- [AWS Well-Architected REL05-BP03](https://docs.aws.amazon.com/wellarchitected/latest/framework/rel_mitigate_interaction_failure_limit_retries.html) advises controlling retries at a single layer, classification, bounded retries and backoff. This model compares only a small time-based retry contract and does not implement jitter or exponential backoff.
- [Huang et al., Metastable Failures in the Wild, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang) supplies a published motivation for overload recovery studies; the demonstration inputs here are independently constructed examples, not replicas of the paper's incident data.
- The existing [resilience-assurance comparison](resilience-assurance.md) covers Chaos Mesh, LitmusChaos, Gremlin, Kubescape and other tools. The graph lab is an offline preflight complement. It neither tests an actual cluster nor establishes that these products lack modeling capabilities.

### Direct modeling comparators

The graph model has meaningful direct precedent. [Stability Sim](https://github.com/marcbrooker/stability-sim) is an experimental browser-based simulator specifically for metastable behavior, queueing, retries and failure schedules. [SimGrid](https://simgrid.org/doc/latest/Tutorial_Algorithms.html) models distributed actors, hosts and network resources. [MiSim](https://github.com/Cambio-Project/MiSim) simulates resilience in distributed software systems; [RTilienceSim](https://github.com/EricssonResearch/RTilienceSim) models service DAGs and multiserver queues. [PerfSim](https://github.com/michelgokan/perfsim) models cloud-native service chains with trace-informed input. [SimBench](https://github.com/joychester/perf_sim_workbench) describes held threads for downstream calls, queueing, replay and SLO measurements. [DeathStarBench](https://github.com/delimitrou/DeathStarBench) supplies end-to-end deployed microservices as a potential external validation testbed; note its license and resource requirements.

The contribution at this stage is an original small implementation with explicit hypotheses, per-required-route observation semantics, adversarial negative controls, a route-order sensitivity audit, and deterministic evidence recomputation. These features are not claimed to be unique across the landscape. A future comparative study must implement equivalent scenarios and measure model fidelity, evidence coverage, error, ease of adoption, and limitations with matched assumptions. No comparative performance or feature-exclusivity claim is made.

## Reproduce

Python 3.11+ recommended; standard library only. From repo root:

```sh
python -m resilience_lab graph-run examples/resilience/shared-gateway.json --json graph-evidence.json --html graph-dashboard.html --gate
python -m resilience_lab verify graph-evidence.json
python -m resilience_lab graph-run examples/resilience/shared-gateway-unobserved.json --gate
python -m resilience_lab graph-run examples/resilience/transient-error.json
python -m resilience_lab graph-study examples/resilience/shared-gateway.json --service gateway --route registration --workers 12 30 60 --rates 4 6 9 --reverse-routes --json graph-study.json
python -m resilience_lab verify graph-study.json
python -m unittest discover -s tests -p 'test_resilience*.py' -v
```

Open `graph-dashboard.html` locally. It is self-contained, script-free, and escapes user-derived text. The dashboard includes each route's success time series, gaps where no arrivals occurred, per-route gates, and the worker-tick cost of blocking on downstream dependencies.

CLI returns 0 for an ordinary successful computation, 1 for a failed requested gate or evidence mismatch, and 2 for input or I/O errors. A failed gate is useful evidence; no changes to infrastructure are applied.

### Scenario contract

All times are integer ticks, not measured latency. All fields are required and unknown fields are rejected.

| Object | Fields |
|---|---|
| Scenario | `name`, `ticks` (8–1000), `fault_start`, `fault_end`, `recovery_window`, `services` (1–16), `routes` (1–8) |
| Service | `name`, `workers` (1–500), `queue_limit` (0–1000), `service_ticks` (1–100), `slow_service_ticks` (normal to 200), `fail_during_fault` (bool) |
| Route | `name`, `path` (1–8 distinct named services), `required` (bool), `deadline`, `attempt_timeout` (both 1–200), `max_retries` (0–5), `min_success` (0 < target ≤ 1), `arrivals` (1–64 segments) |
| Arrival segment | `start`, `end` (exclusive), `per_tick` (1–100). Ordered, non-overlapping segments; missing intervals have zero arrivals. |

Names are bounded identifiers. Route paths can share pools, but the union of directed call edges must be acyclic. At least one route must be required. An upper bound of 160,000 stage visits limits resource use, and JSON input/evidence is limited to 10 MB. The lab accepts explicitly configured synthetic timings only; it does not collect traffic or connect to hosts. The model supports read-only/idempotent conceptual requests; retries for mutating operations would require independent idempotency analysis.

### Execution semantics

Within each tick, all local completions due at that tick are processed in deterministic attempt-ID order; terminal completions and errors release all held workers. Stale queued tasks are optionally discarded. Completed nonterminal stages forward into the next service, then new external arrivals and due retry timers are issued, and each pool dispatches its FIFO waiting queue onto idle slots. Arrival ties between routes use declared scenario order; results may therefore depend on tie-breaking. A local service stage holds a slot for the configured duration, and if it calls another service the slot remains occupied until the downstream chain terminates. Queue rejection, deadline rejection or shedding terminates the attempt and releases every held ancestor.

A service fault is selected at stage dispatch during the global half-open fault interval. Its configured duration changes, and a fault error can be returned at completion. There is no simulation of partially changing already-running service duration. Timeout is measured from front-door issuance and retry timers fire on timeout, irrespective of whether a previous attempt is queued, running, rejected, or completed late. A successful logical request suppresses later retries; duplicate or late terminal completions never count twice. The propagation policy blocks retries and downstream forwards after the original deadline; the shedding policy additionally removes expired or superseded queued tasks. It does not cancel running local work.

The scoring horizon includes the last arrival cohort's full deadline. Pre/post success is measured by **arrival cohort**, not instantaneous completion. Recovery is the first post-fault sequence of the configured number of consecutive, nonempty cohorts meeting the threshold. A zero-tick recovery is not a literal measured zero recovery time; it means the first post-fault cohorts eventually met their deadlines. A route with no observed pre-fault or post-fault arrivals cannot pass. A rare required route cannot be averaged away by a high-volume route.

### Reproducible demonstration results

Numbers below are produced by the included fixtures; they are not production benchmarks or independent validation:

| Scenario | Baseline | Deadline only | Deadline + stale shedding | No retries |
|---|---|---|---|---|
| Shared gateway, registration route (post-fault success) | 0.0% | 93.9% | 100.0% | 100.0% |
| Shared gateway, status route (post-fault success) | 0.0% | 88.2% | 95.5% | 95.5% |
| Isolated transient error (successful logical requests of 20) | 20 | 20 | 20 | 19 |

The shared-gateway scenario declares two required paths. Its status store has no configured slowdown; the collateral failure arises through synchronous worker occupancy at a shared gateway. Under the combined policy the first observed recovery windows begin at ticks 0 and 5 after fault end for registration and status respectively. Deadline-only fails the all-route 90% threshold because the status route remains at 88.2%. The no-observation fixture ensures a healthy general route does not mask a missing critical status route. The transient-error fixture shows disabling retries is not an unconditional improvement.

The evidence records scenario values, outcomes, route cohorts, per-pool occupancy, algorithm identifier, SHA-256 digest, selected supporting-control references, and limitations. The verifier recomputes rather than just checking the digest. A digest is not an attestation. Existing selected [NIST references](resilience-assurance.md#evidence-and-compliance-boundary) remain supporting engineering evidence only.

### Capacity and arrival-order sensitivity

The graph study replaces the specified service's worker capacity and the specified route's rate across its existing traffic segments, varying every combination. Optional reversal of route declaration order checks whether simultaneous arrival tie-breaking alters any policy's post-fault route fraction or the candidate gate. It retains every case, five policies, route metrics and the hash of each full recomputable report. Limits are 32 cases and a combined upper bound of one million stage visits before five-policy evaluation. It is a deterministic grid, not a statistical confidence interval.

The supplied 3×3 grid in both declaration orders yields **11 of 18** candidate passes and **7 of 9** order-sensitive pairs by the specified criterion; worst observed registration and status success are 34.8% and 0.0%. This deliberately broad sensitivity result rules out a blanket claim that the combined mitigation suffices. Report sensitivity and failed cases along with the attractive example.

## Controlled local mechanism measurement

The `testbed` command is **not** another discrete-event model: it uses actual local thread pools, a monotonic clock and synchronization events to verify the structural occupancy mechanism. Two tasks occupy both shared gateway workers while holding synchronous downstream calls on an explicit latch. A status task is submitted either to this same pool or to a separate one-worker bulkhead. The latch is held for the same configured observation interval in both conditions, and released safely on completion or error. No network, production service, additional package, or externally targeted fault is used.

```sh
python -m resilience_lab testbed --trials 8 --observe-ms 100 --json local-worker-measurement.json
python -m resilience_lab check-measurement local-worker-measurement.json
```

Maximum 20 paired trials and a configured hold budget of five seconds per condition; the experiment alternates ordering between conditions. Both conditions acknowledge two occupied upstream slots before submitting the status request. The separate integrity checker validates the stored observations, summary and hash without pretending that wall-clock timing can be recomputed; the deterministic `verify` command intentionally rejects measurement reports.

In the [included recorded run](../examples/resilience/evidence/local-worker-measurement.json) (eight paired trials, configured 100 ms hold, Python on macOS), shared status started before release in 0/8 trials, isolated status started before release in 8/8 trials. Median status start delay was about 106.36 ms in the shared condition and 0.095 ms in the isolated condition; the actual median hold was about 106 ms due to scheduling overhead. These are local thread-scheduling measurements around an artificial event latch, with only eight observations per condition. They are **not** production latency measurements, general performance improvement estimates, or confidence intervals; there is no conversion between the graph simulation's ticks and these times. The probe may be delayed by host scheduling in other environments, and unexpected bulkhead outcomes must be retained and reported, not filtered.

This demonstrates the shared-capacity blocking mechanism and an isolation control independently of the simulator. It does not validate the graph simulator's quantitative predictions, policy gates, retries or real service deployment. The next external validity milestone is a separately parameterized isolated RPC testbed with observed arrival and completion traces.

See the [independent narrow comparator and held-out worker trace validation](resilience-validation.md) for actual matched agreement, explicit boundary disagreement, and measured falsification of tight-deadline predictions.

## Validation design and next evidence milestones

The tests include a hand-calculated two-stage chain (2+3 ticks of local compute, 3 upstream dependency-held worker-ticks), admission rejection and release, exact deadline boundaries, propagation before expiry, conservation of attempts, worker and queue bounds across 175 deterministic policy/case combinations, a cross-route dependency cycle rejection, evidence tampering, no-observation negative control and a retry-benefit counterexample. These checks demonstrate internal consistency, not external accuracy.

1. Register acceptance conditions before calibration: compare cohort success, queue depth, occupancy and recovery against a controlled isolated testbed, with a fixed observation horizon and a held-out combination of workload and latency settings.
2. Use a small local-only service testbed instrumented with arrival/deadline, worker occupancy and trace events. Quantify timing and scheduling differences; report both favorable and unfavorable cases and measurement uncertainty. Do not translate simulated ticks into seconds without calibration.
3. Extend structured inputs from explicitly sanitized timing traces and dependency manifests, preserving an auditable provenance record and checking missing routes instead of assuming full coverage.
4. Evaluate concurrent fan-out, retry budgets, active cancellation and backoff as separate hypotheses, compare against alternative models and existing tools on matched scenarios, and publish an independent reproduction kit before asserting external validity.
5. Apply only to explicitly authorized environments and independently assess any control alignment. Organizational deployment and compliance involve scope, controls, operational evidence and qualified review beyond this tool.
