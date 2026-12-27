# SecPipeAI Resilience Lab: evidence-first availability engineering

**Status: experimental offline prototype.** The original IDS research remains available; the resilience lab is a separate, zero-dependency module. It is not a certified security product, production digital twin, vulnerability scanner, or attack tool.

## Why this direction

Incidental degradations can become sustained outages when feedback mechanisms interact in a shared worker pool. Security scanners can identify bad configurations; controlled chaos platforms can exercise deployed infrastructure. Neither capability alone establishes whether a particular combination of timeout, retry, deadline, queue, and capacity settings will recover under a specified workload. Existing chaos and reliability platforms already provide extensive testing, automation, and dependency management, so this project is an experimental complement, not a replacement or a claim of market-wide novelty.

The research foundation is [Metastable Failures in the Wild (OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/huang-lexiang). The hypothesis to test is whether local queue and retry interactions can create sustained unavailability after a temporary slowdown and when mitigation policies outperform or fail to outperform a baseline.

## Positioning and public project review

| Project | Documented strength | Relationship to this project |
|---|---|---|
| [Chaos Mesh](https://chaos-mesh.org/docs/next/basic-features/) | Kubernetes-native controlled fault experiments and workflows | Complement with fast synthetic preflight; validate hypotheses later against isolated workloads |
| [LitmusChaos](https://docs.litmuschaos.io/docs/) | Cloud-native experimentation and declarative workflows | Complement with parameter sensitivity and reproducible evidence before staging runs |
| [Gremlin](https://www.gremlin.com/docs/reliability-management-overview) | Reliability tests, dependencies, scores and ongoing test programs | Do not compete on platform breadth; focus on accessible offline modeling, counterexamples and transparent assumptions |
| [Kubescape](https://kubescape.io/docs/frameworks-and-controls/) | Config and image checks mapped to security frameworks | Complement with one specific dynamic availability model, not substitute for security checks |
| [REA](https://github.com/morluto/rea) | Evidence-backed local software inspection | Design inspiration: local-first, inspectable evidence and explicit limitations; no code or analysis engines copied |
| [K8sQuest](https://github.com/Manoj-engineer/k8squest) | Hands-on Kubernetes learning scenarios | Education inspiration: portable synthetic scenarios; no live cluster needed for the lab |
| [OpenTelemetry](https://opentelemetry.io/docs/) | Common observability instrumentation and telemetry | Future import path for measured service timings and arrival patterns, subject to privacy and calibration |

This comparison is based on documented capabilities; it is not an exhaustive feature or performance benchmark. Do not infer competitors lack a feature because it was not identified in this review.

## Quickstart

The module is compatible with Python 3.9+ for historical reproduction, but use a supported Python release (3.11+ as of December 2026) for ongoing use. Zero additional dependencies. From the project root:

```sh
python -m resilience_lab run examples/resilience/campus-registration.json --json evidence.json --html dashboard.html
python -m resilience_lab verify evidence.json
python -m resilience_lab sweep examples/resilience/campus-registration.json --queues 0 40 180 --timeouts 4 8 12 --retries 0 1 2 --json study.json
python -m unittest discover -s tests -p test_resilience_lab.py -v
```

Open the generated HTML report locally. It has no script or external network dependency. Use `--gate` to opt into a CI decision: exit 0 for the candidate meeting the scenario threshold and observing a recovery window, 1 for failing the model policy, and 2 for invalid input or I/O error. A failed gate is an invitation to investigate, not an instruction to change or deploy production configuration.

The separate [call-path graph extension](resilience-graph.md) models shared synchronous pools with route-level observation gates. Three single-pool synthetic scenarios are supplied: campus registration, public-service portal, and a negative-control overload. They do not represent any named organization, government service, or real traffic.

## Model specification

All units are integer ticks. New requests arrive at a configured constant rate, with bounded workers and a FIFO waiting queue. A fixed-duration service slowdown affects attempts dispatched during its configured interval. Every logical request has a scoring deadline, and each attempt times out independently. Completing by both limits counts once per logical request. Queue rejection may cause a later timed retry, if permitted. Policy choices determine whether expired deadlines prevent new attempts and whether stale queued work is discarded. Active work is not interrupted. The deterministic event ordering is documented in the engine. The run continues beyond the arrival horizon to give the final cohort its scoring deadline.

Metrics include pre-fault and post-fault success, logical attempts/retries, queue rejects, stale shedding, stale completions, peak queue, latency for **successful** requests, and recovery (the first post-fault run of the configured number of consecutive cohorts meeting the target). A zero-tick recovery means the first post-fault cohorts eventually met their deadlines in this model, not instantaneous operational restoration.

Five policy configurations: baseline, deadline propagation only, stale shedding only, both, and no retries. The no-retries comparison is especially important: the simulator can falsify the preferred policy. The demonstration does not model transient application failures where retries may be helpful; do not turn its results into a universal recommendation. Empty recovery means it was not observed within the finite horizon.

The factorial study varies queue size, timeout and retry count, runs all policies for each case, and preserves results and hashes. Results are deterministic sensitivities, not confidence intervals or estimates of real populations.

## Research and adoption roadmap

1. Add realistic traffic traces, calibrated latency distributions, cancellation of active work, retry budgets and circuit breakers; extend the initial [bounded call-path graph](resilience-graph.md) to parallel fan-out and dynamic topology.
2. Build isolated testbeds with controlled faults and instrument them through OpenTelemetry. Pre-register thresholds and compare simulation outputs with measured outcomes on held-out scenarios.
3. Import sanitized manifests and proxy policies from owned environments without executing or changing cluster resources. Require explicit mapping from configuration units to model assumptions.
4. Publish independent reproduction kits, negative results, multiple workload classes, and an empirical comparison against appropriate baselines.
5. Create optional policy-as-code integrations and a complete OSCAL-compatible export only after validating required schemas, assessment scope, controls, observations, and provenance. Add maintainer reviews, signed releases, SBOMs, and supply-chain provenance before any production recommendation.
6. Evaluate with opt-in university and public-sector test partners using synthetic/non-sensitive data, and independent assessors where warranted.

## Evidence and compliance boundary

The JSON report records its scenario and results with canonical SHA-256 hashes, and the verifier re-executes the model. Hashes are not signatures or proof of identity. The report marks every control reference **supporting evidence only**, never a compliant/pass determination.

| Framework or requirement | What the prototype can support | What is absent |
|---|---|---|
| [NIST CSF 2.0](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf), PR.IR-03/04 | Hypothesis tests for resilience and capacity | Organizational implementation, operational verification and broader CSF outcomes |
| [NIST SP 800-53 Rev. 5](https://csrc.nist.gov/pubs/sp/800/53/r5/final), selected CP-4, SA-11, SC-5 references | Limited engineering evidence for modeled recovery and developer tests | System-specific controls, assessment plans, authorization, actual exercises, anti-DoS safeguards |
| [CISA Cross-Sector Cybersecurity Performance Goals](https://www.cisa.gov/cross-sector-cybersecurity-performance-goals) | Starting evidence for recovery discussions | Incident response practice, actual restoration tests, program-wide controls |
| [FedRAMP Rev5](https://www.fedramp.gov/2026/reference/rev5-control-guidance/) | Potential input to a selected availability control assessment | Required system scope, security package, independent assessment, authorization and continuous monitoring |
| [SOC 2 Trust Services Criteria](https://www.aicpa-cima.com/resources/download/2017-trust-services-criteria-with-revised-points-of-focus-2022) | Engineering artifacts relevant to availability discussions | Independent CPA examination of a service organization's controls, design and operating effectiveness as applicable |
| [NIST OSCAL](https://pages.nist.gov/OSCAL/documentation/schema/assessment-layer/) | Conceptual alignment with observations and evidence | Schema-valid assessment results and applicable system/assessment references |
| Sector obligations (education, healthcare, finance, federal systems) | No protected records are required for simulation | Applicability, privacy, security, legal determinations and organization-specific controls |

Before an organization relies on this project, characterize its own system, select controls and obligations with qualified people, calibrate and validate the model, and manage evidence in restricted storage. The local test suite cannot certify any organization or claim conformance with all compliance regimes. No assertions of sponsorship, university acceptance, national adoption, journal publication, or production performance are made.
