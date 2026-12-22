<h1 align="center">
  <img src="frontend/app/floorplan3d-logo.svg" alt="FloorPlan3D" width="360" />
</h1>

FloorPlan3D is a single-host application that converts a 2D floor-plan image into a reviewable semantic segmentation and downloadable 3D geometry. A Next.js interface communicates with a Flask API. A separate CPU worker runs a ResNet50 U-Net model with attention, stores the segmentation for user review, and generates GLB and OBJ files from the reviewed mask.

<p align="center">
  <a href="docs/snaps/video.mp4"><img src="docs/snaps/workflow-preview-hq.webp" alt="FloorPlan3D workflow animation. Open the full video." width="960" /></a>
</p>

<p align="center"><a href="docs/snaps/video.mp4">Watch the workflow video</a></p>

The workflow is intentionally review-based: model predictions are not accepted automatically. Users can correct the labels, calibrate a plan distance, set vertical dimensions, inspect the generated model, and download the resulting files.

> **Current release status: HOLD.** The operational handoff dated December 15, 2026 records a successful API-path staging test for one real sample. A later nonce-based Content Security Policy correction passed header and browser hydration checks. Trained-model holdout quality and public production readiness remain unqualified. Do not expose this configuration to the public internet. See [Testing and current status](docs/TESTING_AND_STATUS.md).

## What the application does

- Accepts one PNG or JPEG floor-plan image per job.
- Runs five-class semantic segmentation: **background, wall, door, window, and floor**.
- Presents the saved label mask for inspection and correction before geometry generation.
- Supports an optional two-point distance calibration for horizontal scale.
- Accepts plan-level vertical dimensions and overrides for hosted openings.
- Builds a 3D scene and exports **GLB** and **OBJ** artifacts.
- Provides perspective, top-down orthographic, and selected-opening front orthographic inspection views in the browser viewer.

The application does not infer dimensions from drawing annotations, automatically approve predictions, or guarantee survey-grade or construction-grade measurements. Scale and geometry should be reviewed against the source plan.

## User workflow

```mermaid
flowchart TD
    A["Choose a PNG or JPEG floor plan"] --> B["Upload and create a private job"]
    B --> C["Start segmentation explicitly"]
    C --> D["Worker predicts five semantic classes"]
    D --> E["Review saved labels and fitted outline"]
    E --> F{"Corrections needed?"}
    F -->|"Yes"| G["Paint labels and save a new mask revision"]
    G --> E
    F -->|"No"| H["Set optional scale and vertical dimensions"]
    H --> I["Confirm review and queue geometry"]
    I --> J["Worker creates GLB and OBJ"]
    J --> K["Inspect and download the model"]
```

The fitted boundary outline is read-only; edits apply to the saved label mask. Each successful mask save creates a new revision. Geometry generation requires confirmation of the reviewed mask revision.

## System architecture

The supplied Compose configuration runs the frontend, API, worker, and Caddy on one host. The API and worker share a private jobs volume containing SQLite state and job artifacts. Only the worker receives the trained checkpoint, through a read-only bind mount.

```mermaid
flowchart LR
    Browser["Browser"] --> Caddy["Caddy\n127.0.0.1:80 / 443"]
    Caddy --> Web["Next.js web\nport 3000 in container"]
    Web -->|"/api/v1 rewrite"| API["Flask API + Waitress\nport 5000 in container"]
    API --> Store["Private jobs volume\nSQLite + job files"]
    Worker["Worker supervisor\nCPU inference + geometry"] --> Store
    Checkpoint["Operator-supplied checkpoint"] -->|"read-only mount"| Worker
    Worker -->|"labels, preview, GLB, OBJ"| Store
```

### Main components

| Component          | Technology                                                    | Responsibility                                                                             |
| ------------------ | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| Frontend           | Next.js 16, React 19, TypeScript, Tailwind CSS 4              | Upload, progress, mask review, measurement inputs, 3D inspection, and downloads            |
| API                | Flask 3.1.2 and Waitress                                      | Upload validation, job authorization, state changes, mask revisions, and artifact delivery |
| Job store          | SQLite and private local files                                | Job records, artifact metadata, admission data, worker heartbeat, and generated files      |
| Worker             | Python 3.12 and CPU PyTorch                                   | Model loading, segmentation, geometry generation, and artifact publication                 |
| Segmentation model | ResNet50 encoder with U-Net-style decoder and attention gates | Predicts the five floor-plan classes                                                       |
| Geometry           | Shapely, Trimesh, and mapbox-earcut                           | Converts label regions into geometry and exports GLB/OBJ                                   |
| Local ingress      | Caddy 2.10.2                                                  | Loopback-only HTTP-to-HTTPS redirect and reverse proxy                                     |

The queue is represented by job state in SQLite. This source snapshot does not contain Redis, PostgreSQL, a cloud object-storage service, a hosted inference endpoint, or a multi-host job queue.

## Model and checkpoint

The trained checkpoint is **not included** in the repository or container build context. An operator must supply a trusted compatible five-class checkpoint and its SHA-256 digest from an independently trusted release source.

The checkpoint is mounted read-only into the worker at `/models/checkpoint.pth`. The API and frontend containers do not receive that mount. Before loading, the worker verifies the checkpoint digest and then requires a strict state-dictionary match with the model architecture. A missing, unreadable, mismatched, or invalid checkpoint prevents the worker from loading the model. There is no bundled weight file, automatic model download, fallback checkpoint, or public model-download route.

See [Model and inference](docs/MODEL_AND_INFERENCE.md) for the architecture, preprocessing, rotation inference, checkpoint checks, and worker behavior.

## Run the supplied local staging stack

The provided container topology is intended for private, single-host staging. It is **not currently a ready-to-use public deployment**; review the release status above before starting it.

Requirements:

- Docker with Docker Compose.
- An operator-supplied trusted five-class checkpoint and its independently obtained SHA-256 digest.
- An absolute checkpoint path on the host, outside the source checkout and the jobs volume.
- Host permissions that allow container UID `10001` to read the checkpoint.

Set the required values before starting Compose.

**Linux/macOS**

```sh
export FP_CHECKPOINT=/private/models/best_model.pth
export FP_CHECKPOINT_SHA256="<trusted-release-sha256>"
export FP_CPU_THREADS=2

docker compose up -d --build
```

**Windows PowerShell**

```powershell
$env:FP_CHECKPOINT = "C:/private/models/best_model.pth"
$env:FP_CHECKPOINT_SHA256 = "<trusted-release-sha256>"
$env:FP_CPU_THREADS = "2"

docker compose up -d --build
```

The full Compose stack publishes Caddy on `127.0.0.1:80` and `127.0.0.1:443`. It does not publish the web container's port `3000` or the API's port `5000` to the host. The configured local site is `https://localhost`.

Check API readiness through the local proxy:

```sh
curl -k https://localhost/api/v1/health/ready
```

The frontend generates a per-request nonce-based Content Security Policy in
`frontend/proxy.ts`. Caddy no longer sets a CSP, so Next.js inline scripts can
hydrate without `unsafe-inline` in `script-src`. The response is marked
`Cache-Control: no-store` so a nonce is never reused from a cached HTML
response.

For detailed configuration, private checkpoint permissions, logs, health behavior, backup, restore, and cleanup, see [Operations](docs/OPERATIONS.md).

## Development and verification

The container definitions use Python 3.12 for the API and worker, and Node.js 24 for the frontend. The frontend lockfile is committed. For native development, the root project instructions use an isolated Python environment, CPU PyTorch, the model requirements file, and separate API, worker, and frontend processes. The full commands and environment details are in [Operations](docs/OPERATIONS.md).

The repository includes Python tests for API/pipeline behavior, boundaries, data preparation, maintenance, worker supervision, and geometry regularization. It also includes an offline model smoke test, a synthetic browser smoke test, and a frontend assembly-reveal test.

Typical checks from the supplied documentation are:

```sh
# Install pytest separately; test_regularize.py imports it.
python -m pip install pytest

# From the repository root
python -m unittest discover -v
python -m pytest -v tests/test_regularize.py
python -m tests.model_smoke

# From frontend/
npm ci
npm run test:assembly
npm run typecheck
npm run build
```

The model smoke test uses a temporary **untrained** checkpoint to verify model construction, strict loading, output shape, and repeatable inference. It does not measure the quality of the trained model. The browser smoke test uses a synthetic segmentation worker; it is not a trained-model or current Caddy-HTTPS browser qualification.

The current recorded test results and their scope are documented in [Testing and current status](docs/TESTING_AND_STATUS.md). Those results come from the supplied operational handoff and were not rerun while preparing this README.

## Data, limits, and operational behavior

- **Supported uploads:** PNG and JPEG, one image per job. The configured defaults are 16 MiB per file, 8,192 pixels per side, and 4 million decoded pixels.
- **Job access:** there are no user accounts. Each upload returns a job-scoped bearer capability held in browser application memory. Reloading or closing the tab loses the browser's copy of that capability; there is no login-based recovery.
- **Job lifetime:** the default expiry is 24 hours. Expiry checks restrict access, but physical deletion requires the cleanup command or an operator-configured schedule.
- **Execution model:** the supplied worker and SQLite job store are designed for a single host. The project does not provide a distributed queue or multi-host SQLite setup.
- **Cleanup:** the host cleanup script is dry-run by default. Applying cleanup requires `--apply`; it removes up to 50 eligible expired jobs per run by default. No cron job or systemd timer is installed by the project.
- **Backups:** backup and restore commands are provided. The encrypted host backup script requires `age`, `flock`, an operator-supplied recipient, and a private destination. Backup pruning is disabled; no live external backup or host-loss recovery is claimed in the recorded handoff.

These are implementation defaults and supplied operating procedures, not a capacity promise, service-level objective, or approved retention policy. Review [Jobs and storage](docs/JOBS_AND_STORAGE.md), [Security](docs/SECURITY.md), and [Operations](docs/OPERATIONS.md) before handling real plans or private data.

## Current qualification status

The operational handoff records the following as of **December 15, 2026**:

- The staged API completed one real sample through upload, segmentation, review-state retrieval, geometry generation, and protected GLB/OBJ downloads. Artifact hashes and sizes matched the private database records, and the exports re-imported with non-empty geometry and finite bounds.
- The Linux Python suite was recorded as passing 56 tests and 22 subtests. The model smoke test, frontend assembly tests, type check, and production build were also recorded as passing.
- The frontend uses a per-request nonce-based CSP generated by `frontend/proxy.ts`; Caddy no longer sends a CSP. Header nonce matching and browser hydration checks passed with no CSP violations or React #412 errors.
- Trained-model holdout quality remains blocked because a permissioned holdout manifest and aligned canonical-source class-ID masks were not available. Training class order was not independently trusted through a signed training configuration or release record.
- Disposable backup, restore, and cleanup drills passed, but the external backup recipient and separate backup destination were not configured. A live backup and host-loss recovery are not claimed.
- Public ingress, production proxy-chain behavior, public rate limiting, certificate renewal, automatic scheduling and alerts, production resource limits, throughput under load, and production deployment remain unverified.

**Disposition: HOLD.** The handoff states that no production deployment, public exposure, release, or cutover was performed. Public release requires the outstanding security, model-quality, staging, operations, backup, and rollback gates to be resolved and explicitly approved. See [Testing and current status](docs/TESTING_AND_STATUS.md) for the detailed evidence and limits.

## Documentation

The [`docs/`](docs/INDEX.md) folder contains the detailed technical and operational documentation.

| Document                                                                           | Contents                                                                            |
| ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| [Documentation index](docs/INDEX.md)                                               | Documentation map, scope, and evidence conventions                                  |
| [Features](docs/FEATURES.md)                                                       | User workflow, review tools, measurements, model inspection, and boundaries         |
| [Architecture](docs/architecture.md)                                               | Runtime components, request flow, job states, and deployment boundaries             |
| [API reference](docs/API_REFERENCE.md)                                             | Implemented routes, authorization, request and response contracts                   |
| [Technology stack](docs/TECHNOLOGY_STACK.md)                                       | Declared libraries, runtimes, and their roles                                       |
| [Model and inference](docs/MODEL_AND_INFERENCE.md)                                 | Model structure, preprocessing, inference, and checkpoint validation                |
| [Geometry and measurements](docs/GEOMETRY_AND_MEASUREMENTS.md)                     | Mask conversion, openings, scale, dimensions, and mesh output                       |
| [Jobs and storage](docs/JOBS_AND_STORAGE.md)                                       | SQLite records, job capabilities, artifacts, limits, and maintenance snapshots      |
| [Dataset, training, and qualification](docs/DATASET_TRAINING_AND_QUALIFICATION.md) | Annotation conversion, dataset manifests, training, and evaluation tools            |
| [Security](docs/SECURITY.md)                                                       | Upload validation, authorization, private files, checkpoint, and ingress boundaries |
| [Operations](docs/OPERATIONS.md)                                                   | Compose setup, configuration, health, backup, restore, and cleanup                  |
| [Testing and current status](docs/TESTING_AND_STATUS.md)                           | Test entry points, dated evidence, blockers, and release disposition                |

## Repository layout

```text
FloorPlan3D/
├── backend/       # Flask API, model/inference, jobs, worker, geometry, maintenance
├── frontend/      # Next.js UI, review workflow, and Three.js model viewer
├── ops/           # Caddy, backup/cleanup scripts, model qualification, status
├── tests/         # Python pipeline, API, boundary, maintenance, and smoke tests
├── training/      # Dataset conversion, training, metrics, and evaluation utilities
├── docs/          # Technical and operational documentation
├── compose.yaml   # Single-host Docker Compose services and named volumes
└── README.md      # Project entry point and documentation overview
```

## Scope and non-goals

FloorPlan3D currently provides an image-to-segmentation-to-mesh workflow with human review. It is not an account-based project-management system, collaborative editor, BIM authoring tool, structural-analysis application, building-code checker, or substitute for professional measurement and design review. It does not provide guaranteed geometric accuracy or a qualified public production service in the state represented by the supplied handoff.
