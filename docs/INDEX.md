# FloorPlan3D documentation

This folder documents the checked-in FloorPlan3D implementation. Dated operational evidence from `ops/STATUS.md` is identified separately from current source behavior.

## System at a glance

The diagram shows the runtime components included in the supplied Compose configuration. Caddy is the loopback-only entry point; the API and worker share the jobs volume, while the worker alone receives the read-only model checkpoint.

```mermaid
flowchart LR
    Browser["Browser"] --> Caddy["Caddy<br/>127.0.0.1:80 / 443"]
    Caddy --> Web["Next.js web"]
    Web -->|"/api/v1 rewrite"| API["Flask API<br/>Waitress"]
    API --> Jobs["jobs volume<br/>SQLite + private artifacts"]
    Worker["CPU worker<br/>+ supervisor"] --> Jobs
    Worker -->|"read-only mount"| Checkpoint["Trusted checkpoint"]
    Worker -->|"labels / preview / GLB / OBJ"| Jobs
```

## Documentation map

| Document                                                                     | What it covers                                                                               |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| [Features and workflow](FEATURES.md)                                         | User-visible upload, segmentation review, measurement, 3D inspection and session behavior    |
| [User workflow walkthrough](USER_WORKFLOW_WALKTHROUGH.md)                    | Ordered screenshots from the landing page through the generated 3D model                      |
| [Technology stack](TECHNOLOGY_STACK.md)                                      | Declared dependencies, runtime technologies and storage/operations components                |
| [Security](SECURITY.md)                                                      | Upload, authorization, private storage, checkpoint and ingress security boundaries           |
| [Architecture](architecture.md)                                              | Runtime components, request flow, worker boundary and repository layout                      |
| [API reference](API_REFERENCE.md)                                            | Implemented HTTP routes, authentication, request bodies and response shape                   |
| [Jobs and storage](JOBS_AND_STORAGE.md)                                      | SQLite schema, job lifecycle, capability tokens, artifacts, limits and maintenance snapshots |
| [Model and inference](MODEL_AND_INFERENCE.md)                                | Five-class model, preprocessing, rotation inference, checkpoint loading and worker behavior  |
| [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md)                    | Mask vectorization, openings, scale calibration, elevations and GLB/OBJ output               |
| [Dataset, training and qualification](DATASET_TRAINING_AND_QUALIFICATION.md) | SVG-to-mask preparation, manifests, training, metrics and model qualification                |
| [Operations](OPERATIONS.md)                                                  | Compose services, configuration, local ingress, security boundaries, backup and cleanup      |
| [Testing and current status](TESTING_AND_STATUS.md)                          | Test entry points, recorded staging evidence, release blockers and unverified areas          |

## Start here

- For the user workflow and a basic run, start with the root [README](../README.md).
- For how requests pass through the application, read [Architecture](architecture.md).
- For endpoint contracts, read the [API reference](API_REFERENCE.md).
- For declared dependencies and runtime technologies, read [Technology stack](TECHNOLOGY_STACK.md).
- For security controls and unresolved deployment boundaries, read [Security](SECURITY.md).
- For deployment and private-data handling, read [Operations](OPERATIONS.md) and [Jobs and storage](JOBS_AND_STORAGE.md).

## Scope and evidence

The repository includes the application, backend, frontend, tests, training utilities, Compose configuration and operational scripts. The trained checkpoint and private plan data are not checked in.

The documentation distinguishes three kinds of statements:

- **Implemented behavior** is described from the current source files.
- **Recorded evidence** is attributed to `ops/STATUS.md` and is treated as evidence from the dated run described there, not as a guarantee of current production behavior.
- **Unverified or blocked behavior** is stated as such. It is not promoted to a supported production capability.

## Current code and historical records

New jobs use `DEFAULT_VERTICAL_DIMENSIONS` in `backend/measurements.py`. Older database rows may receive `LEGACY_VERTICAL_DIMENSIONS` during migration; see [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md). The Compose stack exposes Caddy at `https://localhost`, not the web container's port 3000. The current CI workflow is `.github/workflows/ci.yml`. Older status notes may describe prior source revisions; consult the current code for implemented behavior.

## Documentation maintenance rule

When implementation changes, update the relevant document only after checking the corresponding source. Keep historical test results dated, separate them from current verification, and do not document a planned deployment, scheduler, rate limiter, model-quality threshold or recovery objective as implemented unless the repository and its evidence demonstrate it.
