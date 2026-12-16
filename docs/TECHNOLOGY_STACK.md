# Technology stack

- [Frontend](#frontend) · [Backend runtime](#backend-runtime) · [Model and inference](#model-and-inference)
- [Geometry and file formats](#geometry-and-file-formats) · [Persistence and operations](#persistence-and-operations) · [Training and evaluation](#training-and-evaluation)
- [Development and test tooling](#development-and-test-tooling) · [Not present in this source snapshot](#not-present-in-this-source-snapshot) · [Related documentation](#related-documentation)

> Technologies and pinned dependency declarations found in the supplied FloorPlan3D source export. Package versions shown with ranges are the ranges declared in `frontend/package.json`, not independently verified lockfile resolutions.

## Frontend

| Technology             | Declared version | Role                                                                  |
| ---------------------- | ---------------- | --------------------------------------------------------------------- |
| Next.js                | `^16.2.0`        | App Router application, production web server and `/api/v1/*` rewrite |
| React / React DOM      | `^19.2.0`        | Interactive workflow and component rendering                          |
| TypeScript             | `~5.9.3`         | Typed frontend source; strict compiler mode is enabled                |
| Tailwind CSS           | `^4.1.0`         | Utility styling                                                       |
| `@tailwindcss/postcss` | `^4.1.0`         | Tailwind integration through PostCSS                                  |
| Three.js               | `^0.182.0`       | GLB loading, rendering, cameras, controls and assembly reveal         |
| Lucide React           | `^0.562.0`       | Interface icons                                                       |
| `clsx`                 | `^2.1.1`         | Conditional class composition                                         |
| `tailwind-merge`       | `^3.4.0`         | Tailwind class conflict merging                                       |
| `tw-animate-css`       | `^1.4.0`         | CSS animation utilities                                               |
| `tsx`                  | `^4.20.6`        | Runs the TypeScript assembly-reveal test                              |

The frontend container uses `node:24-bookworm-slim`. The Docker build runs `npm ci`, `npm run typecheck`, `npm run build` and then removes development dependencies for the runtime image.

## Backend runtime

| Technology    | Declared version    | Role                                                 |
| ------------- | ------------------- | ---------------------------------------------------- |
| Python        | 3.12 container base | Backend and worker runtime                           |
| Flask         | `3.1.2`             | HTTP API and request handling                        |
| Waitress      | `3.0.2`             | Production WSGI server                               |
| NumPy         | `2.2.6`             | Image labels and numerical processing                |
| Pillow        | `12.2.0`            | Image decode, orientation, mask and preview handling |
| Shapely       | `2.1.2`             | Planar footprints, topology and geometry operations  |
| Trimesh       | `4.11.1`            | Extruded scene construction, validation and export   |
| mapbox-earcut | `2.0.0`             | Polygon triangulation used by mesh extrusion         |
| SciPy         | `1.15.3`            | Image/geometry processing utilities                  |

The backend dependency file also pins Flask's resolved runtime dependencies: Blinker, Click, ItsDangerous, Jinja2, MarkupSafe and Werkzeug. SQLite is provided by Python's standard library; there is no separate database server dependency.

The API image is based on `python:3.12-slim`. It runs as the `floorplan` user with UID `10001` and starts Waitress on port `5000`, with four threads and the configured request-body limit.

## Model and inference

| Technology  | Declared version | Role                                                   |
| ----------- | ---------------- | ------------------------------------------------------ |
| PyTorch     | `2.10.0`         | Model definition, checkpoint loading and CPU inference |
| torchvision | `0.25.0`         | ResNet50 encoder and image transformations             |

The worker Docker target installs the CPU wheels from the PyTorch CPU package index. The runtime architecture is a ResNet50 encoder with a U-Net-style decoder and attention gates. The trusted trained checkpoint is supplied by the operator and is not stored in this repository export.

## Geometry and file formats

| Technology / format | Role                                                                   |
| ------------------- | ---------------------------------------------------------------------- |
| Shapely             | Polygon construction, unions, openings, boundaries and topology checks |
| Trimesh             | Extrusion, scene validation, GLB and OBJ export/re-import              |
| mapbox-earcut       | Triangulation engine for polygon extrusion                             |
| PNG                 | Source-image storage, color previews and one-channel label masks       |
| GLB                 | Binary glTF artifact used by the browser viewer                        |
| OBJ                 | Secondary downloadable geometry export                                 |
| SVG                 | Labeled vector annotation input for dataset preparation                |
| XML                 | Intermediate annotation output produced by the dataset converter       |

The mask contract is a one-channel 8-bit PNG with class IDs 0 through 4. The color preview is not an input to the geometry pipeline.

## Persistence and operations

| Technology            | Role                                                                        |
| --------------------- | --------------------------------------------------------------------------- |
| SQLite                | Local job, artifact, admission and worker metadata in `FP_ROOT/jobs.sqlite` |
| Local filesystem      | Private job directories and artifact bytes beneath `FP_ROOT`                |
| Docker Compose        | Runs API, worker, web and local Caddy ingress services                      |
| Caddy `2.10.2-alpine` | Loopback-only HTTPS staging ingress for `https://localhost`                 |
| `age`                 | Encrypts operator-triggered backup archives in `ops/backup.sh`              |
| `flock`               | Serializes host backup and cleanup wrappers through a shared lock           |
| SHA-256               | Checkpoint, source/derived artifact and backup integrity checks             |

The application does not use a network database or object-storage service in this snapshot. The Compose `jobs` named volume is shared by the API and worker; `caddy_data` and `caddy_config` persist Caddy state.

## Training and evaluation

| Technology            | Declared version  | Role                                               |
| --------------------- | ----------------- | -------------------------------------------------- |
| OpenCV headless       | `4.11.0.86`       | Dataset image processing and annotation conversion |
| Matplotlib            | `3.10.8`          | Training/evaluation plots                          |
| tqdm                  | `4.67.1`          | Training progress display                          |
| PyTorch / torchvision | See model section | Training and inference architecture                |

The training requirement file includes the backend model dependencies and adds OpenCV, Matplotlib and tqdm. The dataset converter parses a constrained SVG annotation format; it is not a general-purpose SVG rendering engine.

## Development and test tooling

- `unittest` is used by the Python integration and boundary test modules.
- `pytest` is used by `tests/test_regularize.py`, but is not declared in the supplied requirements files.
- Python Playwright is used by `tests/browser_smoke.py`; Playwright is not declared in the supplied runtime or training requirements.
- The frontend assembly-reveal test uses `tsx --test`.
- TypeScript checking uses `tsc --noEmit`; production frontend compilation uses `next build --webpack`.

The source export lists `frontend/package-lock.json`, but does not include its content. This document therefore reports the package declarations from `package.json` and does not claim exact resolved frontend dependency versions.

## Not present in this source snapshot

The supplied source does not show Redis, PostgreSQL, Supabase, cloud object storage, a hosted inference API, a distributed task queue, Kubernetes configuration, a general-purpose authentication provider or a production CDN. The job queue and metadata are local SQLite; artifacts are stored on the local filesystem volume.

No CI workflow configuration is present in the supplied 69-path file listing. `ops/STATUS.md` has a historical note about local exercise of a CI definition, but the definition itself is not available in this export.

## Related documentation

- [Architecture](architecture.md)
- [Model and inference](MODEL_AND_INFERENCE.md)
- [Dataset, training and qualification](DATASET_TRAINING_AND_QUALIFICATION.md)
- [Operations](OPERATIONS.md)
- [Testing and current status](TESTING_AND_STATUS.md)
