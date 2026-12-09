# FloorPlan3D · Verify the delivered build and finish the remaining work

**Start with Phase 0 on the actual target branch.** The delivered project already implements the browser → private Flask job → segmentation → editable mask → calibrated geometry → GLB/OBJ workflow. The earlier 80% was an engineering estimate. Use the exit tests below to track completion. The first repair is a reproduced snapshot failure. The largest unknown is the behavior of the genuine trained model on representative plans.

## Starting evidence · 9 December 2026

Local branch `implementation`, clean at inspection. Full commit `615eade6ef1f649d73469e048c3a78400be4d358`. This is the reconstructed project revision. The checkout has no configured Git remote. The delivered ZIP has SHA-256 `b0346b5f3af1d03025f5eb392a6d1b124230866f0726f91e4601f96a6bcb0e35`; its archived file contents matched the local commit. A real upstream checkout can have a different SHA.

| Finding and evidence level                                                                                                                                                                                                                                                                                               | Impact                                                                                                                                                                  | Next action     |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| **Reproduced.** In `backend/maintenance.py::snapshot`, expired artifact rows and job rows are filtered using two reads of the clock. In a disposable job, those reads were forced to expiry minus one second and expiry. The snapshot raised `ValueError: Database integrity check failed` and published no destination. | A healthy service can fail to make a backup at an expiry boundary.                                                                                                      | Phase 1A.       |
| **Confirmed in code.** `backend/app.py::create` and `backend/jobs.py::admit` count the direct API peer. Next proxies requests in `frontend/next.config.mjs`. The API default is 12 admissions per peer per hour.                                                                                                         | Users behind the same frontend can consume a common quota. Actual client identity at the deployed edge needs testing.                                                   | Phase 2A.       |
| **Confirmed in code.** `backend/app.py::ready` defaults the expected model ID to the worker's reported ID. `compose.yaml` supplies checkpoint settings to the worker but omits the expected identity from the API.                                                                                                       | Readiness alone cannot detect a healthy worker serving an unintended model configuration.                                                                               | Phase 1B.       |
| **Confirmed in code.** `backend/maintenance.py::cleanup` processes expired database rows; `Store.create` publishes source bytes before inserting the job.                                                                                                                                                                | A crash before registration can leave private files outside normal job cleanup. Expired rows also count against the 128-job default until purged.                       | Phase 2B.       |
| **Verified with fixtures.** The 14 regression tests cover API isolation, masks, geometry, data metrics, restore and worker replacement. The model smoke uses untrained weights; the browser smoke uses injected labels.                                                                                                  | These checks cover integration. Learned accuracy, production latency and real-plan dimensional quality require separate evidence.                                       | Phases 3–5.     |
| **Confirmed in tracked config.** `.github/workflows/ci.yml` runs on push and pull request. It runs Python tests, frontend install/typecheck/build, then builds the API Docker target. There is no deploy step or frontend lint script in the delivered project.                                                          | A green hosted run alone does not build/launch all three services, execute the two smoke scripts or establish whether an external hosting integration deploys on merge. | Phases 0 and 6. |

### Baseline run on the inspected revision

I exported the exact commit to a clean working directory and ran the checks there. Python 3.12.16 and Node 24.22.3 were used. The Python checks reused the isolated dependency sets installed during implementation. The frontend used a new lockfile install. The source checkout remained clean.

| Check                                                   | First attempt in this run                                                                       | Retry or outstanding gate                                   |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Python unittest discovery                               | Passed, 14 tests in 8.544 s                                                                     | None                                                        |
| CPU model smoke                                         | Passed strict state/hash load and repeated four-rotation inference on a 96 × 53 synthetic image | Genuine checkpoint remains a separate Phase 1C input        |
| npm ci, typecheck, production build                     | All passed; Next 16.5.1                                                                         | None                                                        |
| Chromium browser smoke against built frontend and Flask | Passed upload, segmentation, edit/save, confirmed generation, loaded GLB preview and download   | Uses injected segmentation; staging needs trained weights   |
| Additional controlled expiry-boundary probe             | Failed snapshot verification as described in the first finding                                  | Reproduced on baseline; fix and retest assigned to Phase 1A |
| API/worker/web containers, hosted CI, deployment        | Skipped locally: Docker CLI absent, no Git remote or PR, no target deployment attached          | Run at the specified downstream gates                       |

### Copy-paste kickoff for the coding agent

> Use FloorPlan3D-Agent-Runbook.md as the working agreement. Start with Phase 0. Record the actual target SHA, preserve local changes and verify the existing implementation before changing behavior. Read only the current phase, its named files and their callers/tests unless a failure requires more context. Run the first failing check, fix its cause within scope, rerun it, then run affected integration checks. Continue through dependency-ready tasks. If an input is missing, record the exact blocked gate and continue independent work. End each phase with the five-line handoff below. Ask me about product behavior, scope, policy or production-risk changes. I control push, PR creation, merge and production operations unless I explicitly authorize them.

## Phase 0 · Reproduce the current 80%

**Deliverable:** dated baseline report with SHA, environment, per-command outcome and first failures. **Scope:** isolate the revision, run existing checks and describe failures before applying any fixes.

1. Run the following in the intended repository. Inspect the configured target branch; never assume it is main. Read root instructions, `README.md`, `ops/STATUS.md`, `.github/workflows/ci.yml` and `compose.yaml`. Inspect other deployment files if present upstream. For a ZIP-only checkout, record its digest and whether Git metadata exists. Do not invent an upstream branch.

   ```sh
   git status --short --branch
   git remote -v
   git branch -vv
   git rev-parse HEAD
   ```

   When an upstream is configured and the target is known, fetch it; resolve the intended target ref to a full SHA. Use an unused worktree path and local branch name. Example after setting `BASE_REF` to the confirmed remote tracking ref:

   ```sh
   BASE_SHA=$(git rev-parse "$BASE_REF^{commit}")
   git worktree add -b floorplan/qualification ../floorplan-qualification "$BASE_SHA"
   cd ../floorplan-qualification
   ```

   If uncommitted user changes form part of the proposed target, identify them and agree the base before including them. Do not stash, reset or overwrite them. Keep raw logs and fixtures in a private directory outside the worktree. Record only redacted commands/results in shared reports.

2. Use Linux, Python 3.12 and Node 24, as in CI. Run each command from the project root unless the command enters another directory. Use a fresh virtual environment or an existing isolated project environment. For a fresh environment:

   ```sh
   EVIDENCE=$(mktemp -d "$HOME/floorplan-evidence-XXXXXX")
   python3.12 -m venv "$EVIDENCE/venv"
   . "$EVIDENCE/venv/bin/activate"
   python -m pip install -r backend/requirements.txt opencv-python-headless==4.11.0.86
   python -m unittest discover -v
   (cd frontend && npm ci && npm run typecheck && npm run build)
   ```

   If the repository occupies your home directory, choose an alternate private evidence location outside Git. Capture the exit code of each command. If a shell pipes through tee, enable pipefail. Expect 14 tests on the supplied revision; on a newer revision compare test names and investigate disappearances. Run an upstream lint command if it exists.

3. Run both deeper checks. The model smoke strictly loads an untrained fixture and repeats four-rotation prediction. The browser smoke starts its own local API/frontend on ports 5000/3071 and verifies actual GLB loading. Keep those ports free. Set `CHROMIUM` to an installed compatible Chromium executable.

   ```sh
   python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
   python -m tests.model_smoke
   python -m pip install playwright
   python -m tests.browser_smoke
   docker build -f backend/Dockerfile --target api -t floorplan-api:baseline .
   ```

   When a check fails: record attempt 1, environment, first actionable error and user impact. Fix missing tools in the environment; add a source fix only after reproducing a source defect. Rerun the same check, then its dependent checks. Mark Docker, hosted CI or trained assets individually blocked if unavailable.

**Exit:** exact revision and test outcomes recorded, failures assigned, unrelated changes absent. Restore the ZIP's expected behavior before feature work if there is a regression. A missing trained checkpoint does not block the fixture checks or the snapshot fix.

## Phase 1 · Fix snapshot consistency and bind readiness to the selected release

**Inputs:** Phase 0 report; real weights needed only for 1C. **Deliverable:** one focused reliability patch and a separate model identity record.

- **1A · Snapshot expiry.** Extend `tests/test_pipeline.py::test_restore_and_expiry` or add a focused test beside it. Create a survivor and a second job expiring at T using temporary storage. Patch `backend.maintenance.now` so a snapshot beginning at T−1 crosses T between the two expiry predicates. Demonstrate the existing failure. In `backend/maintenance.py::snapshot`, capture one cutoff and use it for both deletes. Enable foreign-key enforcement on the destination connection at a transaction boundary where SQLite honors it, after schema/data import if required by dump ordering. Verify `PRAGMA foreign_keys` before filtering. Keep explicit destination integrity/hash verification and atomic directory publication. Use T−1, T and T+1 runs: rows and files agree at the selected cutoff, restored access checks enforce current expiry, and the surviving owner's artifact digest is unchanged. Also inject an invalid artifact and assert no partial destination is published. **No new migration is required for this fix.**
- **1B · Readiness.** `Predictor.load` in `backend/inference.py` already defines the worker ID as `<digest>:<policy>:<rotations>:<device>`. Supply the expected value via `FP_MODEL_ID` to the API for the packaged CPU deployment, derived from the same Compose interpolation inputs as the worker. Keep the checkpoint mount private to the worker. In disposable tests seed a fresh worker record with matching/mismatching IDs, test stale worker and busy-unexpired attempt branches, and assert ready 200/503 respectively. Liveness stays available. Inspect rendered Compose output with fixture paths and digests. Document how a native operator sets the ID.
- **1C · Real model compatibility.** Obtain the trained weights, independently trusted checksum, class order, preprocessing and training revision from the model owner. Run the worker with `FP_CHECKPOINT` and `FP_CHECKPOINT_SHA256`, baseline stretch/four rotations, and a fixed, permissioned rectangular plan. Compare model-grid labels against a trusted lossless reference under the same settings, then check source-space alignment. Record hashes, dimensions, per-class differences and a disposition. If historical reference data are unavailable, mark parity unverified and establish a new baseline. Never relax strict state loading or silently substitute random weights.

**Verification:** run `python -m unittest tests.test_pipeline -v`, then full discovery. Repeat the snapshot test on a restored volume. Commit reliability fixes independently of any product choice. The data owner supplies the Phase 1C evidence.

## Phase 2 · Qualify admission, retention and job recovery

**Deliverable:** tested staging limits and documented handling of expiry/orphaned data. Use the synthetic predictor initially; repeat the load measurement using Phase 4's selected real configuration.

- **2A · Two-client admission.** Put two logical clients through the actual staging ingress. Give them separate capabilities and identical upload names. Have A consume its test quota, then have B create and retrieve a job. Probe repeated stage submission, an over-limit upload and existing reads while compute is busy. Record edge versus API outcomes. Enforce per-client policy at trusted ingress; use an explicitly configured aggregate peer budget in the proxied API. Extend the Compose environment mapping only for settings actually used (`FP_PER_HOUR`, `FP_MAX_JOBS`, `FP_FREE_BYTES`, etc.). Obtain owner values before shipping. Do not trust arbitrary forwarded headers. **Pass:** A is throttled as intended, B remains available within its allowance, replay creates one attempt, and each capability grants access only to its own job.
- **2B · Expiry and reconciliation.** Trace `Store.create/save`, `worker.process` and `maintenance.cleanup/snapshot`. Fixture set: uploaded, queued, running, review, failed, completed, expired and an unregistered generated directory. Confirm expired access is denied immediately, dry-run leaves bytes intact, approved cleanup on disposable data is repeatable, active work stays intact and purge returns 404. Ask the owner whether the current immediate purge or a tombstone grace period is required. For orphaned directories start with a read-only inventory comparing generated keys against committed references on a **quiesced disposable copy**. If inventory or volume pressure justifies automated removal, propose a separate scoped patch with age cutoff, exclusion of live uploads/attempts, containment, idempotence and explicit activation. The existing verified snapshot-to-fresh-volume procedure is an available recovery path.
- **2C · Crash boundaries.** Extend `tests/test_boundaries.py`, `tests/test_watchdog.py` and the pipeline tests only where coverage is missing. Inject failure after temp write, after rename before DB commit, and after successful commit; exercise segmentation and geometry. Test refused disk writes and restoration of DB access. Verify the served files always match the winning revision, failed work exposes a safe code, and the next unrelated job completes. Retain the actual killed-worker test.
- **2D · Load evidence.** Agree the input mix, simultaneous clients, arrival rate, supported dimensions and budgets before the qualification run. Measure creation, queue wait, predict, geometry, private download, p50/p95 total, throughput, peak API/worker RSS and volume headroom including temp files. Run one cold start, repeated warm jobs and a burst past the cap. Record sample counts, hardware and failures. Set limits from measured headroom; tune one variable per retry.

**Exit:** run `python -m unittest tests.test_pipeline tests.test_boundaries tests.test_watchdog -v`. Attach results, the two-client trace, resource table and explicit retention decision. An unavailable staging ingress leaves the staging gate open.

## Phase 3 · Audit real labels and freeze evaluation membership

**Inputs:** licensed dataset and split files, names of supported plan families, data owner. **Deliverable:** private immutable manifest, exception ledger and signed-off validation/test membership.

1. Set `DATA_ROOT`, `SPLIT_DIR` and a fresh external `RUN_ROOT`. Install offline tools in the model environment. Run:

   ```sh
   python -m pip install -r training/requirements.txt
   python -m training.xml_to_mask "$DATA_ROOT" "$SPLIT_DIR/train.txt" "$SPLIT_DIR/val.txt" "$SPLIT_DIR/test.txt" "$RUN_ROOT/data-v1"
   python -m unittest tests.test_data -v
   ```

2. Inspect `training/svg_to_xml.py::parse_svg_with_group_classes` and `training/xml_to_mask.py::build` only for reported failures. Reconcile every requested group against `manifest.jsonl` and `audit.json`; each final mask's histogram must sum to width × height. Check reference selection, SVG/viewBox transforms, angle/orientation, floor/wall/door/window precedence, 4 px wall stroke and removal of components under 25 reference pixels. Inspect actual image/mask overlays before enabling aligned variants. Add a minimal synthetic fixture for every converter defect discovered. Save regenerated outputs in a new directory.
3. Resolve exact and near-duplicate flags, with all variants of a plan in one split. Record exclusions and how class/input coverage changes. Keep an independently authorized real-world holdout separate. The converter produces train/val/test; `training.confusion` can read a separate compatible manifest with rows labeled `holdout`. Do not relabel validation samples to claim independent evidence.

**Exit:** sample identities/digests reproducible, no unexplained skips or unresolved cross-split duplicates in scored data, label owner accepts reviewed mappings. Preserve the last test set untouched through configuration selection. If real data are missing, retain the synthetic pass and report exactly which inputs are needed.

## Phase 4 · Choose and freeze the deployed predictor

**Inputs:** Phase 1C weights and Phase 3 data. **Deliverable:** chosen configuration, validation decision table and independent final report.

1. Agree per-class/opening quality, allowable unsuitable-input outcomes, supported families and resource budgets **before viewing final-test scores**. Defaults in the application are starting points. Execute on the intended CPU:

   ```sh
   MANIFEST="$RUN_ROOT/data-v1/manifest.jsonl"
   python -m training.compare "$MANIFEST" "$FP_CHECKPOINT" "$FP_CHECKPOINT_SHA256" "$RUN_ROOT/compare-v1"
   ```

2. For stretch/fit × one/four rotations, read `comparison.json` plus each candidate's `report.json` and `per-image.jsonl`. Compare door/window component TP/FP/FN, foreground F1/IoU, thin-wall boundaries, source-space overlays and prediction latency on identical membership. Record evidence by plan family. The CLI's peak RSS is a process-lifetime high-water mark. For independent memory comparisons run `training.confusion --split val` in a **fresh process per candidate** with its respective `FP_PREPROCESS` and `FP_TTA`. Separately measure end-to-end latency including queue and mesh work.
3. Select the simplest candidate meeting the agreed bounds. Set both variables in the worker and expected identity in the API; record software, image, model and manifest digests. For every decodable input the system either fails safely or requires review before generation. Evaluate blank sheets, non-plans, photos and hard but usable plans. Document false rejections and unusable predictions reaching review. Seek owner approval before adding automatic rejection or retraining.
4. Run the frozen candidate on final data; save reports under fresh names.

   ```sh
   python -m training.confusion "$MANIFEST" "$RUN_ROOT/final-v1" --split test
   # With an independently prepared, hash-verified holdout manifest:
   python -m training.confusion "$HOLDOUT_MANIFEST" "$RUN_ROOT/holdout-v1" --split holdout
   ```

**Exit:** recorded model identity matches the deployed worker, metrics meet pre-agreed limits, and the owner accepts input limitations. If a candidate fails, return to validation, log the miss, and preserve independence for subsequent release claims.

## Phase 5 · Close geometry, edit and browser acceptance

**Deliverable:** paired mask/mesh cases and focused regression fixes. Use synthetic fixtures for coding while real assets are pending.

| Task                          | Exact action                                                                                                                                                                                                                                                                                                                                                                                                    | Exit evidence                                                                                                                                                                             |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 5A · Isolate the fault        | For an L-shaped plan, courtyard, disconnected floors and horizontal/vertical/diagonal openings, save the model mask, reviewer-corrected mask and both meshes. Use separate jobs for the two generation requests because completed geometry is immutable. Match each mesh to the input revision.                                                                                                                 | Classify failures as wrong label, wrong source coordinate, bad opening association or extrusion/export fault. No need to retrain to fix a mesh generated incorrectly from correct labels. |
| 5B · Geometry regression      | In `backend/obj_generator.py` start at `footprints`, `host_ends`, `build_scene`, `export_scene`. Add a failing fixture for the observed case. Assert cell area/holes, empty space in openings, Y-up bounds, finite geometry, explicit unplaced-opening warnings and reload in both formats. Avoid changing global morphology or unit defaults to fix one plan.                                                  | Targeted geometry test passes; compare prior fixtures; re-open representative exports in browser and intended external 3D software.                                                       |
| 5C · Scale and edit integrity | In `frontend/components/workflow/review.tsx` test points on the displayed source after resize and EXIF orientation. Use one known distance for calibration and another for validation. Double the entered distance and verify doubled planar dimensions with fixed heights. Exercise edit → save → stale edit conflict → generate from the accepted revision. Test missing WebGL with download still available. | Record reference and measured lengths, units, accepted tolerance, mask revision and GLB digest. Extend `tests/browser_smoke.py` for a missing reproducible browser case.                  |
| 5D · Product disposition      | Show actual output for unattached windows, missing floors, clear doors and rail-only windows. Confirm assumed wall/slab heights, estimated-scale wording and OBJ compatibility with the owner.                                                                                                                                                                                                                  | Approved limitations are visible in the UI and operating guide; behavior changes have explicit approval and tests.                                                                        |

**Verify:** full discovery, production frontend typecheck/build and `python -m tests.browser_smoke`. Run the final load measurement from Phase 2 on this geometry/model combination.

## Phase 6 · Release candidate, PR, staging and rollout

**Deliverable:** evidence on the exact candidate SHA, PR text ready for the owner, and a rehearsed deployment/rollback record.

1. **Prepare a coherent revision.** Keep commits focused (snapshot fix/test, readiness/config, any measured model or geometry changes, then operational docs). Update current `README.md` and `ops/STATUS.md`. Date historical validation/incident records; retain earlier failures and resolutions. Check `git status --short`, `git diff --check "$BASE_SHA"...HEAD`, `git diff --stat "$BASE_SHA"...HEAD` and the actual diff. Exclude private samples, credentials, job DBs, model weights, generated frontend output and environment-specific absolute paths.
2. **Verify the combined candidate.** Record `git rev-parse HEAD`; use a clean worktree at that exact commit. Repeat Phase 0 with fresh frontend install and available smoke checks. Run deployment-dependent checks against the same source and record image IDs. Run any new upstream checks. A later code/config commit creates a new candidate; rerun affected checks and the combined release gates. Keep attempt 1, retry and skipped reasons for each command.
3. **Build and rehearse on disposable staging.** Set trusted model path/digest and approved config; choose a fresh Compose project name/volume. Use `docker compose config --quiet`, then `docker compose build api worker web`. The API image and worker target are distinct. Verify the frontend build-time upstream is `http://api:5000`. Confirm checkpoint read permission for UID 10001. Verify database upgrade/recovery against a private synthetic or authorized existing-state copy with active, completed and expired jobs, including capability-protected artifacts. With services drained and the intended `FP_ROOT` selected, run `python -m backend.maintenance verify`, then `backup --destination NEW_DIR` and `restore --backup NEW_DIR --destination NEW_VOLUME` using the same module. Record both digest checks and elapsed restore time. Assert survivor access with owner/other capabilities and expired denial. Check original state still opens.
4. **Apply the actual schema order.** The shipped store initializes schema v1 on first startup and rejects an unknown version. There is no standalone migration runner in this revision. On private staging start `docker compose up -d api` first; verify `PRAGMA user_version` is 1 and liveness responds inside the API container. Start `docker compose up -d worker web`. Through the frontend check `/api/v1/health/ready`, then upload → segment → correct → calibrate → generate → preview/download. If a future change introduces v2, specify and test its migration from v1 before admitting traffic. Do not run the previous binary against an incompatible schema.
5. **Rehearse incidents.** In staging induce worker interruption, loss of write capacity and restart. Verify status/readiness, recovery, queue behavior and owner isolation. Configure alert destination, low-disk/oldest-job/failure thresholds from measurements, confirm an operator receives a staging alert and can correlate it to a stage. Verify TLS and private volume/API boundaries at the intended ingress. Agree retention, backup encryption, acceptable data loss and recovery time. Cleanup stays manual until scheduling and real deletion are explicitly authorized.
6. **Prepare PR text locally.** Include user-visible change, base/head SHA, test matrix, first failures/retries, data/config/migration impact, deployment and rollback order, approvals and unresolved gates. The owner handles or explicitly authorizes push and PR creation. Once a PR exists, check its latest head SHA, required checks and any merge-queue result using the available read-only GitHub UI/CLI. Wait for the required hosted checks on that revision. If a newer commit appears, reassess that head. With no remote/PR or failing required checks, report the precise pending condition and withhold a merge recommendation.
7. **Confirm deploy trigger before merge.** Inspect the target repo's workflows, environments, hosting integration and protected-branch settings with authorized read access or ask the operator. The supplied workflow builds/tests only; an external deploy hook is an open question. If merge deploys automatically, complete staging, approvals, backups and rollback preparation before the owner merges. If deployment is manual, wait for operator authorization after merge.
8. **Rollout and rollback, only when authorized.** Confirm release SHA/image digests, drain new admissions, preserve agreed private snapshot, apply the rehearsed schema/config order, start API then worker/web and confirm readiness before opening traffic. Run one authorized synthetic canary through the affected flow and record deployed SHA, artifact/preview result, access isolation and signals. On blocking failure stop new admissions, return to the previous secure image/config with compatible data or restore the verified snapshot; account for jobs since backup. Do not resurrect legacy filename downloads. Separate tested, staging-verified and production-observed evidence in the report.

## Phase handoff · five lines

1. **Revision and scope** — branch, base SHA, head SHA, phase/task IDs.
2. **Change and impact** — changed files and user-visible behavior, or already implemented and verified.
3. **Checks** — command, environment, first outcome, cause/fix, retry outcome and private evidence location.
4. **Open or blocked** — exact input, decision or access needed, owner and affected gate.
5. **Disposition** — phase exit passed / conditional / blocked, and the next dependency-ready task. Mark PR readiness and production verification separately.

For release: one row per gate with columns _implemented_, _locally tested_, _verified in staging_, _verified in production_, _SHA/image/config identity_, _evidence_ and _owner_. Keep production pending until an authorized rollout is observed.
