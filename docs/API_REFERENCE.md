# API reference

- [Base path and authorization](#base-path-and-authorization) · [Endpoints](#endpoints) · [Job status response](#job-status-response)
- [Request examples](#request-examples) · [Errors and response headers](#errors-and-response-headers) · [Related documentation](#related-documentation)

> HTTP routes implemented by `backend/app.py`. This is a source-derived reference, not an OpenAPI specification.

## Base path and authorization

All application routes use the `/api/v1` prefix. The Next.js frontend rewrites requests under `/api/v1/:path*` to the Flask API using `API_INTERNAL_URL`.

Creating a job does not require an existing account. `POST /jobs` returns an `access_token` once. Every later job-specific request must send:

```http
Authorization: Bearer <access_token>
```

The API stores only a SHA-256 digest of the token. Job IDs are opaque UUID hex strings. The token is a job-scoped capability, not a user account, refresh token or cookie session. The frontend keeps it in application memory.

### Typical API interaction

```mermaid
sequenceDiagram
    participant UI as Next.js workflow
    participant API as Flask API
    participant DB as SQLite job store
    participant Worker as Worker

    UI->>API: POST /jobs + image
    API->>DB: Create uploaded job + source artifact
    API-->>UI: 201 job status + access_token
    UI->>API: POST /jobs/{id}/segment
    API->>DB: Set segment_queued
    API-->>UI: 202 job status
    Worker->>DB: Claim and mark segment_running
    Worker->>DB: Commit labels, preview and review state
    loop Poll until review/completed/failed
        UI->>API: GET /jobs/{id} + Bearer
        API->>DB: Authorize and read status
        API-->>UI: Job status
    end
    UI->>API: PUT /jobs/{id}/mask + If-Match
    API->>DB: Store next mask revision
    UI->>API: POST /jobs/{id}/geometry + review_confirmed
    API->>DB: Set geometry_queued
    Worker->>DB: Commit GLB/OBJ and completed state
    UI->>API: GET /jobs/{id}/artifacts/{kind} + Bearer
    API->>DB: Resolve artifact reference
    API-->>UI: Protected artifact bytes
```

This is the normal successful path. Error responses, stale revisions, worker deadlines and expiry can interrupt it; the endpoint table and error section below describe those conditions.

## Endpoints

| Method and path                           | Purpose                                                    | Request                                                                                                                       | Success response                                                      |
| ----------------------------------------- | ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| `GET /api/v1/health/live`                 | Process liveness                                           | None                                                                                                                          | `{"status":"alive"}`                                                  |
| `GET /api/v1/health/ready`                | Worker/model, database access and disk-reserve readiness   | None                                                                                                                          | `{"status":"ready"}` when ready; otherwise a 503 error                |
| `POST /api/v1/jobs`                       | Create a job and upload its source image                   | `multipart/form-data` with exactly one file field named `image`; no other form fields                                         | 201 with job status fields and `access_token`                         |
| `GET /api/v1/jobs/{job}`                  | Read job status                                            | Bearer capability                                                                                                             | Job status object                                                     |
| `POST /api/v1/jobs/{job}/segment`         | Queue segmentation                                         | Bearer capability; JSON body `{}`                                                                                             | 202 with current job status when newly queued or already in progress  |
| `GET /api/v1/jobs/{job}/openings`         | Read hosted openings, detached openings and fitted outline | Bearer capability; job must be in `review` or `completed` with a mask revision                                                | `mask_revision`, `openings`, `detached_openings` and `fitted_outline` |
| `PUT /api/v1/jobs/{job}/mask`             | Save corrected labels as a new mask revision               | Bearer capability, `Content-Type: image/png`, `If-Match: <mask_revision>`, raw grayscale PNG body                             | Updated job status                                                    |
| `POST /api/v1/jobs/{job}/geometry`        | Confirm review and queue 3D generation                     | Bearer capability; JSON object with `review_confirmed: true` and current `mask_revision`; optional calibration and dimensions | 202 with current job status when queued                               |
| `GET /api/v1/jobs/{job}/artifacts/{kind}` | Retrieve a protected artifact                              | Bearer capability; `kind` is `source`, `preview`, `labels`, `glb` or `obj`                                                    | File response with the corresponding media type                       |

The API does not expose a separate public filename-based download route. Artifacts are addressed by job ID and kind, then authorized against the bearer token.

## Job status response

The status object returned by the API contains:

| Field                          | Meaning                                                                    |
| ------------------------------ | -------------------------------------------------------------------------- |
| `job_id`                       | Job UUID hex identifier                                                    |
| `state`                        | Current lifecycle state                                                    |
| `revision`                     | General job revision; increments on state/attempt and mask changes         |
| `mask_revision`                | Current saved segmentation revision, or `null` before a mask is committed  |
| `width_px`, `height_px`        | Source-oriented image dimensions                                           |
| `expires_at`                   | Unix timestamp after which job access is rejected                          |
| `available_artifacts`          | Artifact kinds available for the source/current mask revision              |
| `error_code`                   | Machine-readable processing failure code, or `null`                        |
| `warnings`                     | Machine-readable non-fatal processing warnings                             |
| `suitability`                  | `needs_review` after a mask revision exists; otherwise `null`              |
| `scale_mode`                   | `calibrated` when a calibration object is saved, otherwise `estimated`     |
| `scale_m_per_px`               | Effective plan scale in metres per source pixel                            |
| `calibration`                  | Two source-pixel points, known distance and unit, or `null`                |
| `vertical_dimensions`          | Resolved plan-level wall/door/window dimensions in metres                  |
| `vertical_dimensions_explicit` | Dimension keys explicitly supplied by the user                             |
| `opening_overrides`            | Resolved per-opening dimension values, keyed by revision-scoped opening ID |

The initial upload response adds `access_token`. The frontend removes that field from the displayed job object and stores it in the in-memory session object.

## Request examples

### Create a job

```sh
curl -X POST http://localhost:5000/api/v1/jobs \
  -F 'image=@floor-plan.png'
```

The supplied Compose file does not publish the API port to the host. This example is for a separately exposed local API or a native development process; through the full local staging stack, use the same-origin web route instead.

### Queue segmentation

```sh
curl -X POST http://localhost:5000/api/v1/jobs/<job-id>/segment \
  -H 'Authorization: Bearer <access-token>' \
  -H 'Content-Type: application/json' \
  -d '{}'
```

### Confirm geometry

The calibration field is optional. When omitted or `null`, the backend uses its estimated plan scale. Coordinates `a` and `b` are points in the source image's pixel coordinate system.

```json
{
  "mask_revision": 1,
  "review_confirmed": true,
  "calibration": {
    "a": [100, 120],
    "b": [300, 120],
    "distance": 4.0,
    "unit": "m"
  },
  "vertical_unit": "m",
  "dimensions": {
    "wall_height": 1.2
  },
  "opening_overrides": [
    {
      "opening_id": "<opening-id-from-the-current-openings-response>",
      "dimensions": {
        "door_head_height": 1.2
      }
    }
  ]
}
```

Only the four supported plan-level dimension keys are accepted: `wall_height`, `door_head_height`, `window_sill_height` and `window_head_height`. Per-opening keys depend on the opening kind. See [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md).

### Save a corrected mask

The mask body is a one-channel 8-bit grayscale PNG, not a colored preview. Pixel values are class IDs 0 through 4. The `If-Match` header must equal the current `mask_revision`.

```sh
curl -X PUT http://localhost:5000/api/v1/jobs/<job-id>/mask \
  -H 'Authorization: Bearer <access-token>' \
  -H 'Content-Type: image/png' \
  -H 'If-Match: 1' \
  --data-binary @labels.png
```

## Openings response

`GET /jobs/{job}/openings` returns data tied to the current `mask_revision`:

- `openings` contains hosted doors/windows with `opening_id`, `kind`, `width_px`, `depth_px`, `axis` and `center`.
- `detached_openings` contains door/window regions not attached to a wall at both ends. These are reported for review and are not converted into the same structural opening geometry as hosted openings.
- `fitted_outline` contains class-grouped polygon boundaries. Each polygon has an `exterior` coordinate ring and zero or more `interiors` rings.

Opening IDs are derived from the kind and opening geometry and are prefixed with the mask revision. Do not reuse an ID after the mask revision changes.

## Errors and response headers

Errors use this JSON shape:

```json
{
  "error": {
    "code": "state_conflict",
    "message": "State conflict."
  },
  "request_id": "<request-id>"
}
```

The API generates an `X-Request-ID` for each request and includes the same ID in error bodies. Responses set `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`. HTTP 429 and 503 responses include `Retry-After: 5`.

Common conditions include:

| HTTP status | Example condition                                                    |
| ----------- | -------------------------------------------------------------------- |
| 400         | Invalid command or request shape                                     |
| 403         | Cross-site upload request rejected                                   |
| 404         | Unknown job, invalid capability or unsupported artifact kind         |
| 409         | State conflict, stale mask revision, or artifact not ready           |
| 410         | Job expiry reached                                                   |
| 413         | Upload, image or request-body limit exceeded                         |
| 415         | Unsupported image/mask media type or format mismatch                 |
| 422         | Invalid image, label mask, calibration, dimensions, geometry or mesh |
| 429         | Admission limit or maximum mask-edit revision reached                |
| 503         | Capacity, disk reserve, storage or worker-readiness condition        |

The table is illustrative, not a complete enumeration of every `Problem` code in the implementation. Unexpected exceptions are returned as a generic `internal_error`; the API log records the exception type with the request ID.

## Related documentation

- [Architecture](architecture.md)
- [Jobs and storage](JOBS_AND_STORAGE.md)
- [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md)
