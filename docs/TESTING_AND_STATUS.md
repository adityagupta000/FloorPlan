# Testing and current status

- [Test layout](#test-layout) · [Run the checks](#run-the-checks) · [What each test covers](#what-each-test-covers)
- [Recorded Phase 5 staging evidence](#recorded-phase-5-staging-evidence) · [Known blockers](#known-blockers) · [Unverified areas](#unverified-areas)
- [Release disposition](#release-disposition) · [Related documentation](#related-documentation)

> Test entry points and the dated qualification evidence recorded in `ops/STATUS.md`. Results below describe that handoff, not a fresh test run performed while writing these documents.

## Test layout

| Path                                   | Scope                                                                                                      | Runner / entry point            |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------- |
| `tests/test_pipeline.py`               | API/job pipeline, job ownership, revision handling, geometry, exports and related integration checks       | `unittest` discovery            |
| `tests/test_boundaries.py`             | Upload and mask boundaries, storage/admission behavior and failure cases                                   | `unittest` discovery            |
| `tests/test_data.py`                   | Dataset manifest and audit behavior                                                                        | `unittest` discovery            |
| `tests/test_maintenance.py`            | Snapshot, restore, verification and cleanup behavior                                                       | `unittest` discovery            |
| `tests/test_watchdog.py`               | Worker supervisor recovery and stale-attempt behavior                                                      | `unittest` discovery            |
| `tests/test_regularize.py`             | Rectilinear and complex-plan smoothing, openings, topology, fallback and export checks                      | `pytest`-style tests            |
| `tests/model_smoke.py`                 | Offline model construction, strict hash check and repeated inference with a temporary untrained checkpoint | `python -m tests.model_smoke`   |
| `tests/browser_smoke.py`               | Browser workflow with a synthetic segmentation worker and temporary local services                         | `python -m tests.browser_smoke` |
| `frontend/lib/assembly-reveal.test.ts` | Assembly motion, camera and lighting behavior                                                              | `npm run test:assembly`         |
| `frontend/lib/decode-mask.test.ts`     | Browser-side grayscale mask decoding and validation                                                        | `npx tsx --test lib/decode-mask.test.ts` from `frontend/` |

`tests/test_regularize.py` imports `pytest` and uses fixtures and pytest decorators. `pytest` is not listed in `backend/requirements.txt`, `backend/requirements-model.txt` or `training/requirements.txt`; install it separately to run that file. The other listed Python test modules use `unittest` test cases.

The frontend `package.json` defines `dev`, `build`, `start`, `typecheck` and `test:assembly`. The mask decoder test can be run directly with `tsx`; there is no `npm test` or `npm run lint` script.

## Run the checks

From the repository root, with the documented Python environment and CPU Torch installed, first install `pytest`. This is needed because `unittest` discovery imports every `test*.py` module, including `tests/test_regularize.py`, which imports `pytest` even though its test functions are collected by pytest rather than by `unittest`.

```sh
python -m pip install pytest
python -m unittest discover -v
python -m pytest -v tests/test_regularize.py
python -m tests.model_smoke
```

The browser smoke test requires a production frontend build, Python Playwright and Chromium. Set `CHROMIUM` to an executable path when using a custom browser; otherwise Playwright uses its installed Chromium. It starts a local API, a synthetic worker and the built frontend on local ports; it is not a test against the trained model or the Caddy HTTPS staging path.

```sh
cd frontend
npm ci
npm run build
cd ..
python -m pip install playwright
python -m playwright install chromium
python -m tests.browser_smoke
```

Frontend checks from `frontend/`:

```sh
npm ci
npm run test:assembly
npx tsx --test lib/decode-mask.test.ts
npm run typecheck
npm run build
```

The CI workflow in `.github/workflows/ci.yml` installs dependencies, runs the Python suite, typechecks and builds the frontend, runs the browser smoke test, and builds container targets. The model smoke test and frontend `tsx` tests remain separate entry points. Check dependencies and platform requirements before running these commands on a new host.

## What each test covers

- **Pipeline and API tests** use temporary SQLite databases and a synthetic predictor. They exercise upload, authorization, state transitions, retries and stale attempts, mask revisions, scale/dimension input validation, opening behavior, mesh construction and GLB/OBJ re-import checks.
- **Boundary tests** cover rejected image/mask inputs, upload decoding constraints, storage capacity and publication/error paths.
- **Dataset tests** exercise manifest construction, split/hash auditing and duplicate detection behavior.
- **Maintenance tests** exercise snapshots, verification, restore and expiry cleanup against temporary data.
- **Watchdog tests** exercise worker supervision when a worker becomes unhealthy or an attempt must be replaced.
- **Regularization tests** exercise rectilinear and complex plans, boundary and axis alignment, wall thickness, opening placement, topology preservation, fallback behavior and export.
- **Model smoke** creates a temporary checkpoint from the architecture's own untrained state dictionary. It verifies digest rejection, strict loading, output shape/class range and deterministic repeated inference. It does not test the supplied trained model's accuracy.
- **Browser smoke** uses a `SyntheticPredictor` and temporary local services. It exercises browser upload, segmentation, mask editing, fitted-outline display, per-opening input and generated artifact download. It is synthetic integration evidence, not a trained-model quality test.

## Recorded Phase 5 staging evidence

`ops/STATUS.md` records a staging qualification dated **2026-12-15**, using runtime-tested source revision `51c5f5bc5047db1270a5dd64a2cabd80c6058adf`.

The staged API path completed one real sample through upload, segmentation, review-state retrieval, geometry generation and protected GLB/OBJ downloads. The downloaded artifact sizes and SHA-256 values matched their database records. Both exports re-imported with non-empty geometry and finite bounds.

| Observation                       | Recorded value | Qualification                                                             |
| --------------------------------- | -------------: | ------------------------------------------------------------------------- |
| Upload                            |        2.219 s | One sample                                                                |
| Enqueue to review                 |        7.010 s | One sample; worker stage 6.427 s, polling-observed queue estimate 0.56 s  |
| Geometry enqueue to completion    |        2.161 s | One sample; worker stage 1.546 s, polling-observed queue estimate 0.553 s |
| Worker readiness after recreation |        33.65 s | Staging observation                                                       |
| Sampled idle worker memory        |  About 810 MiB | Peak memory was not measured                                              |

These values are individual observations, not p50/p95 latency, throughput or capacity measurements. The staging run also checked that readiness returned 503 for a mismatched model identity and 200 for the configured identity.

The Linux Python suite was recorded as passing **56 tests and 22 subtests**. The same handoff records passing `tests/model_smoke.py`, frontend `npm ci`, assembly tests, TypeScript type checking and production build. These are results reported by `ops/STATUS.md`; this documentation task did not rerun them.

Earlier Phase 4 model qualification notes in `ops/STATUS.md` report a checkpoint load-plus-warm-up time of 34.360574 s and repeated inference median of 5.887264 s (mean 5.952164 s, range 5.682688–6.316057 s) on the stated target host/container. Those are separate observations from the Phase 5 sample timings above.

## Known blockers

### HTTPS staging hydration was corrected

The original Phase 5 staging run found that Caddy's `script-src 'self'` blocked Next.js inline scripts and prevented hydration. `frontend/proxy.ts` now supplies a per-request nonce policy and Caddy no longer sets CSP. The later header and browser hydration checks recorded in `ops/STATUS.md` passed. A full trained-model browser qualification remains outstanding.

### Trained-model quality remains unqualified

The real checkpoint's path and trusted digest were verified outside the checkout, and strict hash/state loading passed. However, no permissioned holdout manifest with aligned canonical-source class-ID masks was supplied. Training class-order metadata was also not independently trusted through a signed training configuration or release record. The recorded holdout-quality status is therefore **blocked**.

### Backup and recovery setup is incomplete

Disposable backup/restore and cleanup drills passed in the recorded handoff. The operator's age recipient and separate backup destination were not configured. No live backup or host-loss recovery is claimed. A local pre-rebuild image archive was hash-verified, but rollback was not rehearsed and the archive is not an immutable external recovery reference.

## Unverified areas

The source handoff explicitly leaves the following unverified:

- Full trained-model browser workflow through the current Caddy HTTPS configuration.
- Public ingress, the real upstream proxy chain and production client-identity behavior.
- A real per-client rate limiter at a trusted public ingress.
- Certificate renewal and public-domain TLS behavior.
- Host cleanup scheduling, backup scheduling, external alert delivery and telemetry destinations.
- Production deployment behavior, resource limits, peak worker memory, repeat/concurrent throughput and queue-age behavior under load.
- Holdout accuracy, per-class acceptance thresholds, false-accept/false-reject rates and real-world geometry accuracy.
- Host-loss recovery objectives and an operationally rehearsed rollback.

The API's built-in admission limit is not a substitute for a trusted per-client limiter behind a shared public proxy. No scheduler is installed by the project, and backup pruning is disabled. See [Operations](OPERATIONS.md).

## Release disposition

**HOLD — not approved for public production release by the recorded handoff.**

`ops/STATUS.md` states that no production deployment, release, cutover, public exposure or PR creation was performed during the recorded work. Missing trusted holdout qualification, incomplete external backup configuration and unverified public operations remain release gates. This document does not authorize deployment or deletion scheduling.

The historical handoff references `docs/release.md`, which is not present in the current repository. Its release evidence is not reconstructed here.

## Related documentation

- [Architecture](architecture.md)
- [Model and inference](MODEL_AND_INFERENCE.md)
- [Dataset, training and qualification](DATASET_TRAINING_AND_QUALIFICATION.md)
- [Operations](OPERATIONS.md)
- [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md)
