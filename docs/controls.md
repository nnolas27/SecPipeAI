# SecPipeAI operator readiness record

Status: engineering guidance only. No independent examination or production operating evidence is represented here. The service organization defines its commitments, actual system boundary, applicable criteria and review period with its assessor.

## System boundary

An operator prepares labeled data in a restricted workspace, trains a classifier and publishes approved artifacts to read-only storage. The API receives transformed features and returns predictions. The offline evaluator consumes labels and scores locally. GitHub Actions uses synthetic examples. Hosting, identity providers, data suppliers, secret management, backup storage and downstream actions remain operator dependencies.

Do not expose the API directly to the internet. A shared bearer token cannot identify individual users. Before shared use, enforce per-client identity, authorization, TLS, request size and rate limits at the gateway. Block direct connections, including from other tenants. Disable request body capture. Never deserialize a joblib model from an untrusted source. Verify provenance and digest against an independently approved manifest before mounting it.

## Proposed control register

Owners and cadences below are examples for adoption. Each organization must assign actual people and record execution. A green build alone does not close any row.

| Area | Repository support | Operator action and evidence |
|---|---|---|
| Security · governance and risk | System boundary and failure conditions | Management approves commitments, inventory, training and a risk register. Record reviews after material changes and quarterly. |
| Security · access | Token check, loopback startup, unprivileged containers | IAM owner enforces MFA, least privilege, revocation on departure, periodic access reviews and secret rotation. Retain approvals and denial tests. |
| Security · changes | Read-only CI permissions, pinned action revisions and validation manifest | Release owner requires independent review, protected branches, dependency and image review, approved digests and rollback exercises. Archive change records per release. |
| Security · monitoring | HTTP status codes and input validation | On-call team monitors denied access, failed loads and abnormal volumes. Test alerts and retain incident timelines and corrective actions. |
| Security · suppliers | Environment inventory in CI | Procurement reviews software, data licenses, hosting vendors and incident terms at adoption and renewal. Track exceptions with owners and due dates. |
| Availability | Public liveness probe | SRE defines recovery objectives, checks real model readiness and capacity, restores encrypted backups in isolation and records recovery time and data loss. |
| Processing integrity | Model allowlist, vector validation, paired input digest and policy report | ML owner approves data lineage and threshold before evaluation. Check row alignment, schema, drift and stratified performance for each release. |
| Confidentiality | Restricted mount example and redacted validation errors | Data owner classifies artifacts, encrypts storage and transfer, reviews logs for leakage, tests expiry and destruction including backups. |
| Privacy | Offline two-column input | Privacy owner documents purpose, authority, notices, minimization, access and deletion requests, retention, disclosures and breach handling before processing personal data. |

## Evidence collection and response

For every release, archive the successful workflow URL, source revision, CI validation artifact, reviewer approval, environment and image identifiers, model and data provenance, policy, monitoring results and rollback target in access-controlled storage. CI artifacts expire after 14 days. Apply the organization's approved retention period to the private archive. Never put raw flows, secrets or personal information in public CI logs or issues.

For a failed check, stop promotion and assign an owner. For suspected exposure, isolate affected workloads, revoke credentials, preserve restricted evidence and engage the incident and privacy leads. Assess notification obligations. Rebuild from reviewed sources, restore known-good artifacts, verify negative authorization tests and a known prediction, obtain independent sign-off and record corrective actions.

Suggested evidence fields per control: scope, period, owner, reviewer, test procedure, sample population, result, timestamp, private evidence reference, exception, due date and retest result. Mark missing evidence as open.

Reference the AICPA [system description criteria](https://www.aicpa-cima.com/resources/download/get-description-criteria-for-your-organizations-soc-2-r-report) when defining the service and its dependencies.
