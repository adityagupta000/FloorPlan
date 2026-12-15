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

## Phase 5 staging evidence

**Disposition: HOLD.** Qualification was performed against the existing
`floorplan3d` staging Compose project on 2026-12-15. The runtime-tested source
SHA was `51c5f5bc5047db1270a5dd64a2cabd80c6058adf`, based on merged
`origin/main` `8509a7e11d051b05a20434fe8a9354e38497d896`. The phase branch is
`fix/phase5-release-qualification`. No production deployment, release,
cutover, public exposure or PR creation was performed.

### Release identity

- API image `floorplan3d-api:latest`: local image ID
  `sha256:cc649ccf65429a6e9c2ec5f74980b993843269f6e2e4d11fe57a7ae585cb1d74`.
- Worker image `floorplan3d-worker:latest`: local image ID
  `sha256:71249f346866fe4bd512924e3134f85f58959952843203cd11c3f7a45fde90c7`.
- Web image `floorplan3d-web:latest`: local image ID
  `sha256:b51bf82beac42a248c972779b4d4bf52aa5bc49a27896eb084c525728e3fc2b1`.
- Reused upstream `caddy:2.10.2-alpine`: image ID and recorded repo digest
  `sha256:4c6e91c6ed0e2fa03efd5b44747b625fec79bc9cd06ac5235a779726618e530d`.
  The locally built application images are identified by their local image
  IDs; no separately verified remote registry manifest was used.
- Checkpoint SHA-256:
  `bd08440399f022326bbe4f88524bab97ac5bed4f5f03a84b011ecbf6cecab9ed`.
  Runtime identity:
  `bd08440399f022326bbe4f88524bab97ac5bed4f5f03a84b011ecbf6cecab9ed:stretch:4:cpu`.
- Runtime settings: CPU, one worker, stretch preprocessing, four rotations,
  `OMP_NUM_THREADS=2`, PyTorch threads `2`, `FP_DEADLINE=300` seconds and
  `FP_TTL=86400` seconds. The API's `FP_MODEL_ID` now defaults to this exact
  identity. A mismatch produced readiness 503; the matching identity produced
  200. Live and ready probes both returned 200 with the expected identity.
- The running jobs database reported `PRAGMA user_version=2`. The API and
  worker ran as UID 10001, web as `node`. The worker alone mounted the
  checkpoint read-only. The existing named jobs volume was retained.
- Installed versions observed in the running images: Flask 3.1.2, Waitress
  3.0.2, NumPy 2.2.6, Pillow 12.2.0, Shapely 2.1.2 and Trimesh 4.11.1;
  worker Torch 2.10.0+cpu and torchvision 0.25.0+cpu; web Next 16.5.1,
  React/react-dom 19.3.1 and Three 0.182.0. Frontend npm audit reported zero
  vulnerabilities. No independent audit of all API/worker dependencies is
  claimed.

### Deployment and functional results

Compose validation and builds of the existing API, worker and web services
passed. The web/API/worker had no host-published ports. Caddy alone published
80/TCP, 443/TCP and 443/UDP, all bound to `127.0.0.1`; this was local staging,
not public ingress. The existing jobs and Caddy state volumes were retained.
Caddy was recreated and the localhost leaf certificate hash remained
unchanged. Certificate renewal was not tested. Free space reported for `/data`
was about 996.5 GB; no configured resource limit or peak disk-use test was
verified.

The operator sample completed through the staging API. Upload took 2.219 s.
Segmentation enqueue-to-review took 7.010 s; worker-recorded stage time was
6.427 s and the polling-observed queue estimate was 0.56 s. Geometry
enqueue-to-completion took 2.161 s; worker stage time was 1.546 s and the
polling-observed queue estimate was 0.553 s. These are single-run
observations; the job schema has no enqueue timestamp, so queue figures are
estimates derived from polling, not exact queue measurements.

The generated GLB was 35,064 bytes with SHA-256
`665f2db72d53a706f8529730bfa04e49b37d0f52fe931f323ce8d61cd968484c`.
The OBJ was 44,888 bytes with SHA-256
`9311288240d6c1517df2d56aceb1859b935974a05a9c20daf675b57c4c10b1c2`.
Both protected downloads matched their private artifact records by byte
length and hash; both reimported with nonempty geometry and finite bounds.
This exercised the real worker through the API, not the browser UI.

### Browser, security and recovery

The HTTPS staging page did not hydrate. The current Caddy response CSP has
`script-src 'self'` while the Next page requires inline scripts; the browser
reported React error #412 and the upload button remained disabled. This
prevents the required trained-model browser review, visible edit, WebGL preview
and browser download flow. The Caddy configuration is outside the permitted
Phase 5 file scope and was not changed. The repository's synthetic browser
smoke passed separately with a deterministic synthetic worker; on Windows the
test harness used a runtime-only adapter for unsupported directory `fsync`.
The unmodified smoke fails on Windows at `os.open(directory)`, so the adapted
pass does not establish Linux directory durability or staging UI behavior.

Only the local Caddy ingress exposed host ports, and the worker checkpoint
mount was read-only and exclusive to that service. The real job's protected
downloads succeeded. A wrong-identity readiness response was verified; a
correct identity restored readiness. A proxy-chain audit of cross-job/expired
denial, upload limits, per-client rate limiting, request-header handling and
credential-free logs was not completed. No public hostname, public TLS chain
or remote reachability test was available. An API recreation returned to
readiness and an owner-authorized artifact GET returned 200; the follow-up
hashing script stopped on an unsupported PowerShell/.NET hash API, so no
post-recreation hash comparison is claimed.

Worker recreation reached readiness in 33.65 s and reported no OOM. Sampled
idle worker memory was about 810 MiB; peak memory including the supervisor and
inference child was not measured. A worker crash during a live job, missing or
wrong checkpoint, disk-full condition, database failure and stale-publication
race were not injected. A full rollback rehearsal was not performed. The
previous images were saved in a private local archive whose SHA-256 was
`f3f6eea386d374ff227eccfa0d42e8daf50e9bd093d7194e91d553ce0c414b38`; image
config/layer hashes were verified. This is not an immutable external recovery
reference and may not survive local cleanup.

Disposable backup/restore and cleanup drills passed, including synthetic age
encryption/decryption with an ephemeral test recipient. No operator
`FLOORPLAN_AGE_RECIPIENT`, approved separate backup destination or host
schedule was configured. No live encrypted backup, separate-host restoration,
backup retention decision or host-loss recovery is claimed. Backup pruning
remains disabled. Alert delivery and ongoing host monitoring were not
configured or verified.

### Test results and remaining gates

- Full Linux Python suite: 56 tests and 22 subtests passed. The separate
  `tests/model_smoke.py` passed with its deliberately untrained loader fixture;
  this does not establish trained-model quality.
- Frontend: `npm ci`, `npm run test:assembly`, `npm run typecheck` and the
  production build passed; npm audit reported zero vulnerabilities.
- Synthetic browser smoke: passed with the Windows directory-`fsync` adapter
  described above. The real trained-model browser workflow remains blocked by
  CSP.
- Checkpoint digest, strict loading and runtime inference passed in Phase 4.
  No permissioned holdout, trusted training class-order release record or
  acceptance thresholds were supplied; quality remains unscored.
- Database schema v2, readiness, Compose configuration, named-volume
  persistence across recreation and certificate-state persistence were
  observed. Public ingress, certificate renewal, resource-limit behavior,
  production controls and scheduled maintenance remain unverified.
- Local staging only: production verification is **not performed**. Open
  blockers include the CSP/UI defect, independent model-quality evidence,
  approved backup recipient and destination, host scheduling/alerts, an
  external immutable rollback reference, public hosting/domain/TLS review,
  proxy-chain security checks and explicit production authorization.
