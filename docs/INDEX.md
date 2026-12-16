# FloorPlan3D documentation

This folder documents the FloorPlan3D implementation represented by the supplied source export. It is written against the checked-in code and the operational handoff in `ops/STATUS.md`; it does not describe planned features as if they were delivered.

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

The source export supplied for this documentation contains 69 listed paths, 66 of which contain file content. It includes the application, backend, frontend, tests, training utilities, Compose configuration and operational scripts. It does not include the trained checkpoint, private plan data, training split files, model release package, remote Git history or a deployed environment.

The documentation distinguishes three kinds of statements:

- **Implemented behavior** is described from the source files in this export.
- **Recorded evidence** is attributed to `ops/STATUS.md` and is treated as evidence from the dated run described there, not as a guarantee of current production behavior.
- **Unverified or blocked behavior** is stated as such. It is not promoted to a supported production capability.

## Important source-snapshot discrepancies

1. `backend/measurements.py` defines new-job vertical defaults of 1.20 m wall height, 1.20 m door head, 0.60 m window sill and 1.05 m window head. The root README and a row in `ops/STATUS.md` repeat a different set: 2.50 m, 2.05 m, 0.85 m and 2.05 m. The code also defines that second set as `LEGACY_VERTICAL_DIMENSIONS`, and the `Store` migration applies it to rows migrating from schema version 1. These docs use the code-defined new-job defaults and record the discrepancy in [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md).
2. The root README says to open `http://localhost:3000` after starting the Compose `web`, `api` and `worker` services. The supplied `compose.yaml` does not publish the `web` container port to the host; the full Compose stack publishes Caddy only on loopback ports 80 and 443. See [Operations](OPERATIONS.md).
3. `ops/STATUS.md` references `docs/release.md` and the root README refers to an earlier `docs/README.md` specification. Those files are not present in the supplied export. This documentation does not invent the missing historical release record or original specification.
4. The status handoff mentions that a CI definition was exercised locally, but no CI workflow or configuration file is included in the supplied 69-path export. This documentation therefore does not describe a repository CI pipeline as present.

## Documentation maintenance rule

When implementation changes, update the relevant document only after checking the corresponding source. Keep historical test results dated, separate them from current verification, and do not document a planned deployment, scheduler, rate limiter, model-quality threshold or recovery objective as implemented unless the repository and its evidence demonstrate it.
