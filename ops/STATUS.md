# Implementation and qualification handoff

## Phase 4 model qualification status

- Real checkpoint path and trusted digest: verified outside the checkout.
- Effective identity: `bd08440399f022326bbe4f88524bab97ac5bed4f5f03a84b011ecbf6cecab9ed:stretch:4:cpu`.
- Strict hash/state loading and built-in warm-up: passed.
- Runtime mask: uint8, IDs 0–4, source-orientation dimensions preserved.
- Private sample first inference: `6.316057 s`; repeated median `5.887264 s`,
  mean `5.952164 s`, range `5.682688–6.316057 s` on the target host/container.
- Load plus built-in warm-up: `34.360574 s`.
- Cold HTTPS readiness: `25.422 s`.
- One staged real plan: upload `2.338 s`, upload-to-review `8.697 s`,
  geometry `4.107 s`, segment worker publication `5.581 s`, geometry worker
  publication `1.138 s`.
- Holdout quality: blocked; no permissioned holdout manifest or aligned
  canonical-source class-ID masks were supplied.
- Training class order remains untrusted for a released model until an
  independently signed training configuration or release record supplies it.
- Existing quality helpers: `training.metrics.counts`, `report`, `structures`,
  `training.confusion.evaluate` and `training.compare.main` are present.
  Dataset XML parsing is in `training.xml_to_mask`; no private holdout data
  or class-ID evaluation artifacts are stored in Git.

## Phase 3 persistence status

The maintenance snapshot preserves the source SQLite `PRAGMA user_version`,
uses one expiry cutoff for artifact and job filtering, enables foreign-key
checks on the target, and restores running attempts to `failed/interrupted`.
Use the host scripts for encrypted snapshots and cleanup:

- `ops/backup.sh` requires `age`, `flock`, an operator age recipient and a
  private destination directory.
- `ops/cleanup.sh` is dry-run by default and removes at most 50 eligible
  expired jobs only with `--apply`.
- Both scripts serialize through `/var/lock/floorplan3d-maintenance.lock`.
- Backup pruning is disabled; retention is an independent approval decision.

The December source export contained 32 files. Its SHA-256 is 67b0abb810864a93eaac290d884edc540b05a92600d57b038886935ac008dbb7. It included no remote Git history, frontend manifest, weights, split files, or evaluation artifacts. The root is a reconstructed standalone project. The original proposed specification is in docs/. The implementation and operating instructions in the root README and this file describe the delivered behavior.

| Phase                  | Delivered                                                                                                                                                                                                                                               | Remaining qualification                                                                                                                                                                                                                    |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1. Foundation          | Reconstructed locked frontend build, production type checks, offline model construction, strict hash/state loading and lossless source-resolution PNG labels. Public filename routes removed.                                                           | Compare results to the genuine training checkpoint and baseline release.                                                                                                                                                                   |
| 2. Private jobs        | Bearer capabilities, sanitized RGB sources, SQLite migration, state and revisions, bounded admission, worker, supervisor, staged files, conditional publication, protected downloads.                                                                   | Tune quota and deadline on deployment hardware; check external client migration.                                                                                                                                                           |
| 3. Data and evaluation | Immutable split manifest, transform-aware SVG parser, overlap policy, valid label checks, leak flags, streaming metrics, component matching, per-image errors and sample previews. Training uses the shared architecture and global validation metrics. | Verify licensing, registration and rejected SVG cases. Adjudicate near duplicates and annotation semantics before scoring.                                                                                                                 |
| 4. Inference           | Stretch/fit, one/four exact rotations, shared source-space postprocessing, CPU runtime, four-candidate validation CLI. Every usable prediction enters human review.                                                                                     | Compare configurations on validation, set quality/resource limits, freeze one, then measure held-out quality, false accept/reject rates and target-host throughput. No learned non-plan detector or calibrated automated acceptance claim. |
| 5. Geometry            | Topologically faithful pixel-cell footprints; calibrated or estimated scale; source-overlay editing with optimistic revisions; Y-up GLB and OBJ. Hosted openings expose mask-revision-scoped IDs and fitted widths; plan and per-opening vertical values normalize to metres. | Historical/legacy values recorded in this Phase 5 handoff: 2.50 m wall height, 2.05 m door head, 0.85 m window sill, 2.05 m window head; 30 mm slab with finished floor at 0 mm. The four vertical values are not the current defaults for new jobs. Window frames use four host-depth members with 35 mm profiles where space permits. The 40 mm wall thickness is nominal only. Real-plan elevations still need owner review. |

Current new-job defaults in `backend/measurements.py` are 1.20 m wall height, 1.20 m door head, 0.60 m window sill and 1.05 m window head. The historical vertical values above remain in `LEGACY_VERTICAL_DIMENSIONS` for the version-1 to version-2 database migration.
| 6. Operations          | CPU Compose configuration, production WSGI entry, release checks, JSON logs, health routes, watchdog, manual expiry, backup/restore/verify and CI definition.                                                                                           | Build containers on your host, configure TLS, alerts, resource limits, encrypted backups, retention and release/rollback approval. Complete staging drills before public traffic.                                                          |

## Local checks

- TypeScript and the production Next build passed with the committed frontend lockfile.
- Fourteen automated tests passed with disposable files and SQLite databases, including source-space JPEG segmentation, ownership checks, revision conflicts, simultaneous claims, stale attempt rejection, GLB/OBJ reimport, scale/topology, manifest leakage, matrix arithmetic, backup/restore, expiry and replacement of a stalled subprocess.
- The real ResNet50/attention decoder successfully loaded a hash-verified **untrained** fixture of its own state dict and performed repeated four-rotation CPU inference. No trained weights are distributed.
- Headless Chromium used the built Next application and Flask API with an injected synthetic segmentation worker. The test exercises upload, segmentation, brush correction, protected mask save, confirmed generation, browser preview and GLB download.
- Production deployment, dataset quality, real-world geometry accuracy, throughput and backup recovery objectives remain unverified. Local Python/frontend checks corresponding to parts of the CI definition were run. This does not establish a successful run of the GitHub Actions workflow in `.github/workflows/ci.yml`: hosted CI was not run in this handoff, and the Docker build was not verified because the Docker daemon was not run here.

## Operating limits and decisions

The historical handoff described 12 admissions/hour per directly connected API peer; the exact runtime override, if any, used during the Phase 5 run is not established by this record. The current source default in `backend/config.py` is 100 admissions per client identity per rolling hour. Neither number demonstrates production capacity. Other documented defaults are anonymous access in tab memory; loss of the tab loses its capability; JPEG/PNG only; 16 MiB per file; 8192 px per side; 4 million decoded pixels; 128 stored jobs; 300 s per stage; and 24 h expiry. These are initial configuration values, not promised capacity or an approved production retention policy. The same-origin Next proxy presents itself as the API peer. On shared deployment enforce per-client quotas at trusted ingress and set the API peer budget for aggregate load. Never trust arbitrary forwarded headers. Configure via `FP_` plus the uppercase field name in `backend/config.py`, consistently for API and worker. Configure host and proxy body limits as well. The Compose file exposes selected settings; extend its environment mapping for additional overrides.

Private responses disable caching. Browser copies and already downloaded files cannot be revoked after delivery. The worker publishes immutable files before committing their references. Interrupted attempts can leave unreferenced files until job cleanup. A crash during first upload can also leave an unregistered directory; live services never serve it. A verified backup/restore to a fresh volume excludes all unreferenced files. Keep old volumes private pending owner-authorized disposal. The cleanup command removes expired job records and contents together; after removal requests return 404. No automatic schedule is installed. Persistent expiry without physical cleanup eventually exhausts the admission cap. Record whether backup loss is acceptable, how often cleanup runs, backup encryption and TTL before launch.

The supported supervisor target is single-host Linux. Do not share one SQLite file across hosts. A killed attempt is failed and requires a new explicit job. The readiness endpoint reflects fresh worker health or a running attempt inside its deadline, schema access and disk reserve. Monitor it externally. Alert on repeated 503s, low disk, failed jobs and queue age above your agreed limit. Scrub request headers and bodies at your ingress. No telemetry destination is enabled. A full database/storage outage can block startup. Grant the operator access to private deployment logs, never to arbitrary public diagnostics.

## Staging signoff

1. Hash and identify weights, data, split manifests, code and image digests. Keep an immutable release record. Review dependencies/advisories on the exact release image.
2. Set acceptable input families, per-class/opening targets, concurrency, queue latency, RSS, disk, recovery time and tolerated data loss before the final holdout run.
3. Exercise the application on rectangular scans, photographs, negatives, empty and dense masks. Review correction behavior, scale and GLB in browser and CAD software. Verify the denial paths for other tokens.
4. Measure real peak RSS and stage times under repeat and concurrent uploads. Monitor queue depth, 429/503 responses, free disk and the oldest pending job. Configure operator alert delivery. Rehearse a worker timeout, disk-full and host restart in staging.
5. Back up private state, restore into a fresh volume, verify hashes and authorized reads after changing the clock past expiry. Record measured recovery objectives. Check prior version/schema compatibility and test rollback with admissions drained.
6. Approve TLS, policy, release, migration and any scheduled deletion separately. After an authorized deployment run a synthetic canary and record its result. Do not re-enable the former unowned download route to roll back.

## Phase 5 staging qualification

**Disposition: HOLD.** Staging was qualified on 2026-12-15 from runtime-tested
source `51c5f5bc5047db1270a5dd64a2cabd80c6058adf`. The API now expects the
verified Phase 4 identity
`bd08440399f022326bbe4f88524bab97ac5bed4f5f03a84b011ecbf6cecab9ed:stretch:4:cpu`;
readiness returned 503 for a mismatched identity and 200 for the configured
identity. The API, worker and web images were rebuilt under their existing
names. Caddy was recreated from its existing image. The jobs and certificate
volumes were retained.

The sample completed upload, segmentation, review-state retrieval, geometry
and protected GLB/OBJ downloads through the staging API. Artifact sizes and
SHA-256 values matched the private database records, and both files reimported
with nonempty geometry and finite bounds. Enqueue-to-review was 7.010 s
(worker stage 6.427 s; polling-observed queue estimate 0.56 s); geometry
enqueue-to-completion was 2.161 s (worker stage 1.546 s; queue estimate
0.553 s). Upload took 2.219 s. These are one-plan observations, not latency
percentiles. Worker recreation reached readiness in 33.65 s; no OOM was
reported. Sampled idle worker memory was about 810 MiB; peak memory was not
measured.

The frontend now generates a per-request nonce-based CSP in
`frontend/proxy.ts`; Caddy no longer sends a CSP. The response is marked
`Cache-Control: no-store` so a nonce cannot be reused from cached HTML.
Header nonce matching and browser hydration passed with no CSP violations or
React error #412; selecting the real sample enabled upload. A successful
synthetic browser smoke is recorded separately; on Windows it required a
test-only adapter for directory `fsync`, so it does not verify Linux storage
durability. The real trained-model UI workflow, public ingress, proxy-chain
security, rate limits, certificate renewal, host scheduling/alerts and
production behavior remain unverified.

The Linux Python suite passed (56 tests and 22 subtests), as did
`tests/model_smoke.py`, frontend `npm ci`, assembly tests, typecheck and
production build. The model smoke uses an untrained fixture and is not trained
model quality evidence. No permissioned holdout or trusted training class
order metadata was available. Disposable backup/restore and cleanup drills
passed, but the operator age recipient and separate backup destination are
not configured; no live backup or host-loss recovery is claimed. A local
pre-rebuild image archive was hash-verified, but rollback was not rehearsed
and the archive is not an immutable external recovery reference.

No production deployment, release, cutover, public exposure or PR creation
was performed. The historical handoff refers to `docs/release.md` for detailed
identities and evidence; that file is not included in the current repository.
