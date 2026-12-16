# Security and privacy boundaries

- [Upload validation](#upload-validation) · [Job authorization](#job-authorization) · [Private artifact storage](#private-artifact-storage)
- [Checkpoint handling](#checkpoint-handling) · [Request and browser boundaries](#request-and-browser-boundaries) · [Admission and resource limits](#admission-and-resource-limits)
- [Security boundary map](#security-boundary-map) · [Logging and operational access](#logging-and-operational-access) · [Known security gaps](#known-security-gaps) · [Related documentation](#related-documentation)

> Security controls visible in the current source. This document describes implementation boundaries; it is not a security certification or penetration-test report.

## Security boundary map

```mermaid
flowchart TD
    Client["Browser client"] -->|"Job ID + bearer capability"| Ingress["Caddy loopback ingress"]
    Ingress --> Web["Next.js same-origin proxy"]
    Web --> API["Flask API"]
    API --> DB["Load job row and stored token hash"]
    DB --> Auth["Constant-time token digest comparison"]
    Auth -->|"Mismatch"| NotFound["Return 404"]
    Auth -->|"Match"| Expiry{"Job still unexpired?"}
    Expiry -->|"No"| Gone["Return 410"]
    Expiry -->|"Yes"| Authorized["Authorize job-scoped operation"]
    Authorized --> Files["Resolve registered private artifact"]
    API -->|"Authorized response, no-store"| Client
    Worker["Worker process"] -->|"Read/write private job data"| DB
    Worker --> Files
    Worker -->|"Read-only checkpoint mount"| Checkpoint["Trusted model file"]
    Admin["Host / container administrator"] -.->|"Privileged access"| Checkpoint
    Admin -.->|"Privileged access"| Files
```

The diagram shows the supplied local Compose request path; native development may call the API through its configured local endpoint instead. The worker and host administrator are trusted deployment roles. The bearer token protects API-mediated job access; it does not protect private files or process memory from an administrator with host/container privileges.

## Upload validation

The upload endpoint accepts one `image` file field and rejects additional form fields. The backend:

- Accepts `.png`, `.jpg` and `.jpeg` filename suffixes and verifies that the decoded image format matches the expected format.
- Enforces a 16 MiB source-file limit, 8,192-pixel maximum side and 4,000,000 decoded-pixel limit by default.
- Rejects multi-frame images and treats Pillow decompression-bomb warnings as errors.
- Applies EXIF orientation and composites transparent pixels onto a white background.
- Converts accepted source images into the backend's normalized RGB representation before storing them.

Mask writes require a one-channel 8-bit grayscale PNG with the same dimensions as the original image and only class IDs 0 through 4. The API requires the current `mask_revision` in the `If-Match` header, preventing a stale browser edit from silently overwriting a newer saved revision.

## Job authorization

The application does not have user accounts or password authentication. A successful upload creates a random job identifier and a random bearer capability. The plaintext token is returned once in the upload response. The database stores a SHA-256 digest, and the backend uses constant-time token comparison when authorizing job-specific requests.

The bearer capability is required to read job status, openings and artifacts, save a mask or queue a stage. An invalid ID/token combination returns 404 rather than confirming that a job exists. A job whose expiry time has passed returns 410.

The frontend stores the token in React application state. It is not persisted as a recoverable account session. Users must keep the tab open to retain access in the current browser workflow. Anyone who obtains the token can act with that job's permissions until the job expires or is removed. Files already downloaded by a client cannot be revoked by deleting the server-side job.

## Private artifact storage

The SQLite database and job artifacts live beneath `FP_ROOT`. The root must be absolute and must not itself be a symlink. The store creates restrictive directories and uses generated opaque artifact keys rather than user-supplied filenames.

Artifact bytes are written to exclusive temporary files, flushed and synced, hashed, renamed to their opaque final names and synced at the directory level before metadata is committed. The database records the artifact size and SHA-256 digest. The API serves only artifacts referenced by the authorized job's database records.

API responses set `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. The application does not publish a separate unauthenticated filename-based artifact endpoint. Operators remain responsible for host filesystem permissions, disk/volume encryption and access to the Docker volume.

## Checkpoint handling

The trained checkpoint is not included in the repository or Docker build context. The operator supplies an absolute host path and a trusted SHA-256 digest. Compose mounts the checkpoint read-only at `/models/checkpoint.pth` only in the worker container. The API and web containers do not receive this mount.

The worker checks the open file digest before loading, uses weights-only loading and requires a strict state-dictionary match. Missing, unreadable or mismatched weights prevent the model from loading. This protects against accidentally loading a different file when the configured trusted digest is correct; it does not prove that the model is accurate or benign.

Host or container administrators can still inspect the mounted file, worker memory and private job state. The root README recommends keeping weights outside the checkout and the jobs volume, encrypting host storage and keeping recovery-key custody separate from ordinary server credentials.

## Request and browser boundaries

The API generates an `X-Request-ID` and returns it in response headers and error bodies. Responses also set `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. HTTP 429 and 503 responses include `Retry-After: 5`.

The upload route rejects requests whose `Sec-Fetch-Site` header is `cross-site`. Job-specific API calls use an explicit bearer `Authorization` header rather than ambient cookie authentication.

In the supplied Compose configuration, Caddy publishes only loopback ports 80 and 443. It redirects HTTP to HTTPS for `localhost`, uses its internal certificate authority and overwrites the incoming `X-FP-Client-ID` header with the socket peer before proxying to Next.js. The Flask API accepts that identity header only when the direct peer resolves to the private `web` service. Direct local requests use their socket peer identity.

This is a local staging configuration, not a public-domain ingress design. `frontend/proxy.ts` sets a per-request nonce-based Content Security Policy, and Caddy does not set a second CSP. The earlier hydration failure and subsequent correction are recorded in `ops/STATUS.md`.

## Admission and resource limits

The code defaults include:

| Control                      |     Default | Scope                                                                                   |
| ---------------------------- | ----------: | --------------------------------------------------------------------------------------- |
| Source file size             |      16 MiB | Upload body file                                                                        |
| Decoded image side           |    8,192 px | Either image dimension                                                                  |
| Decoded pixel count          |   4,000,000 | Total image pixels                                                                      |
| Stored jobs                  |         128 | Job records                                                                             |
| Admissions                   | 100 per hour | Client identity visible to API                                                         |
| Simultaneous upload handlers |           2 | API process                                                                             |
| Stage deadline               | 300 seconds | Worker attempt                                                                          |
| Job expiry                   |    24 hours | Job access lifetime                                                                     |
| Minimum free disk reserve    |     256 MiB | Data filesystem                                                                         |
| Geometry command body        |       8 KiB | Stage request JSON                                                                      |
| Mask revisions               |          32 | Edit revision ceiling; further edits are rejected once current revision is at the limit |

These are configurable application defaults, not measured production capacity. The API's per-hour admission counter is based on the client identity visible to the API. When a shared proxy is used, it may see the proxy as the direct peer. `ops/STATUS.md` calls for a trusted upstream per-client limiter and a suitable aggregate API budget before shared/public deployment. No general-purpose public per-client rate-limiting service is included in the current configuration.

## Logging and operational access

The Flask request log records a request ID, route, HTTP status and authorized job ID when available. Unexpected exceptions are logged by request ID and exception type; the client receives a generic error response. The supplied API logging code does not log the bearer token or request body.

The worker and maintenance scripts write operational status and failure information to their process output/log stream. The source handoff recommends restricting operator access to private deployment logs and scrubbing request headers and bodies at any upstream ingress. No telemetry destination or alert-delivery destination is configured.

## Known security gaps

The supplied source and dated operations handoff do not establish the following controls as complete:

- A production public hostname, externally trusted TLS certificate and public reverse-proxy chain.
- A trusted per-client rate limiter at a public edge.
- Certificate renewal procedures for a public deployment.
- Configured external alert delivery or telemetry collection.
- A configured encrypted backup recipient and separate backup destination for the recorded staging handoff.
- Independently validated training-data provenance, signed model class-order metadata or holdout quality results.
- A production penetration test or security certification.

Until the public ingress and rate-limit gaps are resolved, do not expose the current loopback staging configuration directly to the public internet. A successful API test or a hash-verified checkpoint is not evidence that the full public application is secure or production-ready.

## Related documentation

- [Architecture](architecture.md)
- [API reference](API_REFERENCE.md)
- [Jobs and storage](JOBS_AND_STORAGE.md)
- [Model and inference](MODEL_AND_INFERENCE.md)
- [Operations](OPERATIONS.md)
- [Testing and current status](TESTING_AND_STATUS.md)
