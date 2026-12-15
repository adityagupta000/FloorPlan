# Production qualification record

**Current disposition: HOLD.** This audit produced a specification and a codec experiment. No implementation, staging qualification or production verification is attested. Start every gate below with four empty evidence fields. A passing synthetic test cannot substitute for a real-checkpoint or target-host measurement.

| Evidence field         | Record independently for each gate                                                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------------- |
| Implemented            | Change SHA, affected files/symbols, build/config/schema/model versions                                        |
| Tested                 | Exact command and fixture/data digest, environment, result, report link and date                              |
| Verified in staging    | Release and host identity, operator, date, scenario, observations and pass/fail against approved targets      |
| Verified in production | Approval reference, deployed identity and date, safe canary/observed signals and operator signoff, or pending |

| Gate                       | Acceptance evidence required                                                                                                                                                                                                                                                                                                                                     | Accountable role      |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| Build and deployment       | Clean lockfile install, independent type check and production build, Python/native extrusion smoke, frontend/API/worker start from recorded artifacts. Compare released config and dependency hashes. No ignored failing check.                                                                                                                                  | Release engineer      |
| Functional path            | Real JPEG and PNG, asymmetric oriented plan, explicit segment, actual mask review, approved edit path if applicable, scale chosen or skipped, geometry, GLB preview and authorized download. Hash of browser download equals published file. Safe failure and restart when corrupt input/non-plan is processed.                                                  | Application owner     |
| Access and privacy         | Every job read/write/preview/download tested with owner, missing and other token. Duplicate original names isolated. No static volume routes or legacy filename endpoints. Expired results denied. Logs and error bodies pass token/path/metadata redaction checks. Live ingress TLS, exact origin policy and production WSGI config inspected.                  | Security/operations   |
| Data and model             | Permissioned manifests and unique plan splits, reviewed near duplicates/exclusions, valid labels, reconciled pixel denominators. Verified checkpoint identity, no startup download, one loaded model per worker. Fixed shipped predictor scored on independent held-out plans, source grid, per-class/opening/boundary and negative-input results.               | ML owner              |
| Model decision             | Freeze class-specific/geometry-sensitive quality bounds, tolerable false accept/reject rates and minimum representative set coverage with product owner **before** scoring final holdout. Compare validation baseline and alternatives at fixed membership and device. Hold for inadequate samples or unacceptable regression, document known input limitations. | ML + product          |
| Geometry                   | Synthetic area/holes, narrow and diagonal features, connected opening rays, axes, units, calibrated doubling, finite vertices and indices, assumed heights disclosed. GLB loads in browser and independent offline reader. Reviewed real cases with documented limitations.                                                                                      | Geometry + product    |
| Transactions and lifecycle | Migration from every supported predecessor and empty volume, conditional claims and replay, simultaneous requests, reboots at publish boundaries, client disconnect and stale attempt completion. No cross-job write, double publication or partial success. Check record→file hashes after recovery.                                                            | Backend owner         |
| Capacity and performance   | Owner approves arrival pattern, supported dimensions/complexity, capacity budget and latency/queue target based on measured representative target-host workload. Candidate meets approved p50/p95, throughput, peak RAM/disk and backlog limits; excess jobs get bounded refusal, ongoing reads remain available.                                                | Operator + product    |
| Failure recovery           | Hung segmentation and geometry independently terminated, killed worker replaced, next job finishes. Missing checkpoint, read-only/full storage or unavailable metadata store reported via readiness/safe errors. Queue, model identity and interrupted work reconciled.                                                                                          | Operator              |
| Retention and restore      | TTL and backup mode approved, synthetic expiry/cleanup race and interrupted cleanup pass, backup-to-empty-host restoration reconciles hash/ownership/expiry. If ephemeral loss is agreed, prove clean recovery and disclose it. Record actual recovery time/data loss against approved objectives.                                                               | Data owner + operator |
| Monitoring                 | One correlated failed synthetic job traced from API request to terminal stage and operator alert. No sensitive content. Validate operator contact, response and recovery.                                                                                                                                                                                        | Operator              |
| Cutover/rollback           | Verified external client/OBJ migration, secure rollback rehearsal, explicit migration/deploy/cleanup decisions, release manifest and owner signoff. Production canary checks read/write/isolation/preview/telemetry after authorized cutover.                                                                                                                    | Release approver      |

For a gate record: gate · implemented evidence · tested evidence · staging evidence · production evidence · outcome · owner · outstanding action. Initially every gate is pending. Require evidence in the first three columns and resolved launch decisions for go/no-go. Production verification follows authorized deployment. For destructive or disruptive drills link staging evidence plus safe production observation of real config/health; never manufacture production fault evidence. Track any unverified production behavior explicitly. A material model, transformation, geometry, runtime or hosting change reopens the affected gates.

## Phase 4 real checkpoint evidence

Checkpoint:
`bd08440399f022326bbe4f88524bab97ac5bed4f5f03a84b011ecbf6cecab9ed:stretch:4:cpu`.
Strict hash and state loading passed; five repeated private-plan predictions
produced median `5.887264 s`, mean `5.952164 s`, minimum `5.682688 s`,
and maximum `6.316057 s` on the latest run. First prediction was `6.316057 s`.
Predictor load plus built-in warm-up was `34.360574 s`.

Cold HTTPS readiness was `25.422 s`. The real staged job produced upload
`2.338 s`, upload-to-review `8.697 s`, and geometry `4.107 s`. Worker logs
showed segment publication `5.581 s` and geometry publication `1.138 s`;
approximate queue waits were `0.321 s` and `0.357 s`. `FP_DEADLINE=300`,
`OMP_NUM_THREADS=2`, stretch, four rotations and CPU remained effective.

Host: HP Pavilion 15, i5-1340P, 16 logical processors, `15.65 GiB` RAM,
WSL2 Linux. Docker reported worker memory `782.5 MiB`, 7 PIDs and `0.66%`
CPU at the sampled idle post-load state. API memory was `63.77 MiB`; web
memory was `122.6 MiB`. The jobs volume was `1.7 MiB` and retained
source/mask/preview/GLB/OBJ files for the measured job.

Holdout quality is blocked. No permissioned manifest or aligned canonical
source-space class-ID masks were supplied. No acceptance threshold or
quality score is claimed. Training class order, preprocessing/TTA release
metadata and independent target-host queue/peak-memory repetitions remain
missing.
