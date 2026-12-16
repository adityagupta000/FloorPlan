# System architecture

- [Architecture overview](#architecture-overview) · [Request and processing flow](#request-and-processing-flow) · [Runtime components](#runtime-components)
- [Job state flow](#job-state-flow) · [Repository structure](#repository-structure) · [Deployment boundaries](#deployment-boundaries) · [Related documentation](#related-documentation)

> Runtime structure, component responsibilities and the boundaries between the web application, API, worker and private job storage.

## Architecture overview

FloorPlan3D is a single-host application composed of a Next.js frontend, a Flask API, one CPU inference/geometry worker, and a local SQLite-and-filesystem job store. Docker Compose builds and runs these processes. Caddy is included for loopback-only HTTPS staging.

The API and worker share the same private data directory. The database stores job metadata and artifact references; job-specific files are stored in directories under the same root. The trained checkpoint is mounted read-only into the worker container and is not copied into the API or frontend containers.

```mermaid
flowchart TD
    Browser["Browser · Next.js UI"] -->|"Same-origin /api/v1 requests"| Caddy["Caddy · loopback HTTPS staging"]
    Caddy --> Web["Next.js web · port 3000"]
    Web -->|"rewrite /api/v1/*"| API["Flask API · Waitress"]
    API --> DB["SQLite · jobs.sqlite"]
    API --> Files["Private job directories and artifacts"]
    API -->|"queued job records"| DB
    Worker["Worker supervisor + child"] --> DB
    Worker --> Files
    Worker --> Model["ResNet50 U-Net attention checkpoint"]
    Worker -->|"segment or geometry artifacts"| Files
    Worker -->|"commit artifact references and state"| DB
```

Caddy is an optional ingress layer in the local Compose setup. The Flask API and worker are not published as host ports in the supplied Compose file. The `web` container is also not assigned a host port; Caddy is the published entry point for the full stack.

## Request and processing flow

1. The user selects one PNG or JPEG in the browser and uploads it to `POST /api/v1/jobs`.
2. The API validates the upload, creates a job ID and one-time bearer capability, stores the sanitized source image, and writes the initial job record.
3. The user explicitly starts segmentation. The API changes the job to `segment_queued` and returns its current status.
4. The worker claims queued jobs from SQLite, loads the source image and runs the predictor. It stores a grayscale label mask and a color preview, then commits the `review` state.
5. The browser retrieves the saved mask and source image. The user can inspect the labels, paint corrections, set an optional scale, review fitted boundaries and opening information, and set plan-level or per-opening vertical dimensions.
6. Saving a correction creates a new mask revision. Confirming review queues the geometry stage with that exact mask revision and the selected measurements.
7. The worker converts the reviewed mask into geometry, exports GLB and OBJ, verifies the exports, and commits the `completed` state.
8. The browser loads the GLB for interactive inspection and downloads either GLB or OBJ through authenticated artifact routes.

The browser polls the job endpoint while a job is queued or running. Polling begins at 650 ms and backs off up to 8 seconds after request failures. The capability is held in browser application state; it is not stored as a recoverable login or account session.

### Request sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as Browser UI
    participant W as Next.js web
    participant A as Flask API
    participant S as SQLite and job files
    participant R as Worker
    participant M as Predictor and geometry

    U->>W: POST /api/v1/jobs with one image
    W->>A: Rewrite to private API
    A->>S: Validate admission and store source and job
    A-->>U: Job status and one-time access token
    U->>W: POST /jobs/id/segment with bearer token
    W->>A: Rewrite request
    A->>S: Change uploaded to segment_queued
    A-->>U: 202 and job status
    loop While queued or running
        U->>W: GET /jobs/id
        W->>A: Rewrite request with bearer token
        A->>S: Read authorized job state
        A-->>U: Current status
    end
    R->>S: Claim queued attempt
    R->>M: Predict five-class mask
    M-->>R: Source-sized label mask
    R->>S: Save labels and preview and commit review
    U->>W: Save mask or confirm geometry
    W->>A: Authorized write request
    A->>S: Save new revision or queue geometry
    R->>M: Build scene and export GLB and OBJ
    R->>S: Store artifacts and commit completed
    U->>W: GET protected artifact
    W->>A: Rewrite with bearer token
    A->>S: Resolve registered artifact
    A-->>U: GLB or OBJ bytes
```

## Runtime components

| Component         | Implementation                                 | Responsibility                                                                                                 |
| ----------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Web interface     | Next.js App Router, React and TypeScript       | Upload, progress polling, mask review, calibration, dimensions, 3D preview and downloads                       |
| API               | Flask 3.1.2 served by Waitress                 | Upload validation, capability authorization, job state changes, mask revisions, openings and artifact delivery |
| Persistent state  | SQLite in `FP_ROOT/jobs.sqlite`                | Jobs, artifact metadata, admission counters and worker heartbeat/model identity                                |
| Artifact storage  | Private filesystem directories under `FP_ROOT` | Source PNG, label mask, preview, GLB and OBJ files                                                             |
| Worker            | `python -m backend.worker`                     | Model loading, segmentation, geometry generation and artifact publication                                      |
| Worker supervisor | Same `backend.worker` module, parent process   | Restarts child worker after detected timeout/stall and marks interrupted attempts failed                       |
| Model             | PyTorch ResNet50 U-Net with attention gates    | Predicts five semantic classes from a floor-plan image                                                         |
| Geometry          | Shapely and Trimesh, with `mapbox-earcut`      | Vectorizes labels, builds extruded meshes and exports GLB/OBJ                                                  |
| Local ingress     | Caddy 2.10.2                                   | Loopback HTTP-to-HTTPS redirect, internal localhost certificate and response security headers                  |

There is no Redis queue, PostgreSQL database, cloud object-storage service, hosted inference endpoint or separate scheduler in the current repository. Queued work is represented in SQLite and consumed by the worker.

## Job state flow

```mermaid
stateDiagram-v2
    [*] --> uploaded: image accepted
    uploaded --> segment_queued: POST /segment
    segment_queued --> segment_running: worker claims
    segment_running --> review: labels and preview committed
    review --> review: mask revision saved
    review --> geometry_queued: confirmed geometry request
    geometry_queued --> geometry_running: worker claims
    geometry_running --> completed: GLB and OBJ committed
    uploaded --> failed: processing/admission error
    segment_running --> failed: processing error or interrupted attempt
    geometry_running --> failed: processing error or interrupted attempt
    uploaded --> [*]: expiry and cleanup
    review --> [*]: expiry and cleanup
    completed --> [*]: expiry and cleanup
```

The database schema permits the `expired` state, but normal expiry enforcement is timestamp-based: access checks return HTTP 410 when `expires_at` has passed. The cleanup command removes eligible expired jobs and their directories; it does not need to transition each row through `expired` first.

A worker attempt has a unique attempt ID and deadline. Publication updates are conditional on the same attempt still being current, the state still matching, and the job not being expired. A stale attempt cannot commit its output as the current job result.

## Repository structure

| Path                   | Contents                                                                                                |
| ---------------------- | ------------------------------------------------------------------------------------------------------- |
| `backend/`             | Flask application, settings, image validation, model, inference, jobs, worker, geometry and maintenance |
| `backend/migrations/`  | Initial SQLite schema migration                                                                         |
| `frontend/app/`        | Next.js root layout and home page                                                                       |
| `frontend/components/` | Landing page, workflow/review UI, Three.js model viewer and controls                                    |
| `frontend/lib/`        | API client/types, grayscale PNG encoding and decoding, assembly motion/camera, lighting and tests         |
| `ops/`                 | Caddy configuration, backup and cleanup scripts, model qualification command and status handoff         |
| `tests/`               | Python API/pipeline, boundary, dataset, maintenance, watchdog, model and browser smoke tests            |
| `training/`            | Dataset conversion, metrics, validation comparison, confusion/evaluation and training script            |
| `compose.yaml`         | API, worker, web and Caddy services plus named volumes                                                  |

## Deployment boundaries

- The supported supervisor target stated in `ops/STATUS.md` is single-host Linux. The worker supervisor uses Linux `fcntl` locking and process controls.
- Do not share one SQLite data directory between hosts. The job database and files are local shared storage for the API and worker processes on one host.
- The standard Compose worker is CPU-based. Its Dockerfile installs CPU Torch wheels, and the configured model identity ends in `cpu`.
- Only the worker receives the read-only model checkpoint mount. API and web containers do not receive it.
- The frontend sends API traffic through the Next.js `/api/v1/*` rewrite. The rewrite destination is controlled by `API_INTERNAL_URL` at build time.
- The job capability is anonymous and browser-memory scoped. Losing the tab or its in-memory state loses the user's access capability.

The source snapshot does not include a multi-host queue, distributed lock, account system, durable browser session recovery or public production ingress configuration.

## Related documentation

- [API reference](API_REFERENCE.md)
- [Jobs and storage](JOBS_AND_STORAGE.md)
- [Model and inference](MODEL_AND_INFERENCE.md)
- [Operations](OPERATIONS.md)
- [Testing and current status](TESTING_AND_STATUS.md)
