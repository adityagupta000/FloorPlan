# Jobs and private storage

- [Storage layout](#storage-layout) · [SQLite schema](#sqlite-schema) · [Job lifecycle and attempts](#job-lifecycle-and-attempts)
- [Capability access](#capability-access) · [Admission limits](#admission-limits) · [Artifact publication](#artifact-publication)
- [Expiry, cleanup and snapshots](#expiry-cleanup-and-snapshots) · [Related documentation](#related-documentation)

> How a job is identified, authorized, queued, persisted and removed.

## Storage layout

The backend stores all durable job data beneath the absolute private directory configured by `FP_ROOT`. The default native-development value is `<current-working-directory>/var`; the Compose API and worker use `/data`, backed by the `jobs` named volume.

The directory contains:

- `jobs.sqlite` — job metadata, artifact references, admission history and worker heartbeat/model identity.
- One directory per job UUID — opaque artifact files named with generated UUID keys.
- `supervisor.lock` — lock file used by the worker supervisor to prevent multiple supervisor instances.

The API and worker must use the same `FP_ROOT`. The configured root must be absolute and must not itself be a symlink. The store creates it with restrictive directory permissions.

## SQLite schema

`backend/migrations/001_jobs.sql` creates the initial schema and sets `PRAGMA user_version=1`. `Store` performs the in-code migration to schema version 2 on startup. Unsupported schema versions cause startup to fail.

| Table        | Main contents                                                                                                                                              |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `jobs`       | Job ID, token hash, creation/expiry timestamps, source dimensions, state, revisions, attempt/deadline, saved parameters, error/warnings and model identity |
| `artifacts`  | Job ID, artifact kind/version, opaque storage key, byte length and SHA-256 digest                                                                          |
| `admissions` | Hashed client identity and admission timestamp used for the rolling one-hour limit                                                                         |
| `worker`     | Single worker slot, last-seen timestamp and loaded model identity                                                                                          |

The artifact table uses `(job, kind, version)` as its primary key, and each storage key is unique. Artifact rows reference jobs with `ON DELETE CASCADE`. The schema has indexes for queue order, expiry and admission timestamps.

The database is local SQLite, not a network database. SQLite connections enable foreign keys; write operations use `BEGIN IMMEDIATE`. The implementation retries a small number of queue-claim lock/busy failures before returning no claimed job.

## Job lifecycle and attempts

The main states are:

| State              | Meaning                                                                                 |
| ------------------ | --------------------------------------------------------------------------------------- |
| `uploaded`         | Source image accepted and stored                                                        |
| `segment_queued`   | Segmentation requested and waiting for worker                                           |
| `segment_running`  | Worker owns the current segmentation attempt                                            |
| `review`           | Label mask and color preview committed; human review is required                        |
| `geometry_queued`  | Review confirmed and geometry job waiting for worker                                    |
| `geometry_running` | Worker owns the current geometry attempt                                                |
| `completed`        | GLB and OBJ artifacts committed                                                         |
| `failed`           | Processing attempt failed or was interrupted                                            |
| `expired`          | State value allowed by the schema; normal expiry checks use `expires_at` and return 410 |

The worker claims the oldest unexpired queued job, ordered by creation time and ID. It assigns a random attempt identifier and a deadline bounded by both `FP_DEADLINE` and the job expiry time.

A result is committed only when the update still matches the same job, attempt ID, running state, deadline and expiry. If the attempt has been replaced or expired, publication is rejected as stale. The supervisor marks interrupted running attempts as `failed` with `error_code='interrupted'` before restarting the child worker.

Mask edits are revisioned. The API permits editing only while the job is in `review`, requires `If-Match` to equal the current mask revision and refuses edits once the current revision is 32. A successful edit writes a new `labels` and `preview` artifact pair and increments the mask revision. Opening IDs include the revision, so saved per-opening overrides are cleared in the browser when a new revision appears.

## Capability access

At upload, the API creates:

- A random UUID-hex job identifier.
- A random URL-safe bearer token.
- A SHA-256 digest of the token for storage in SQLite.

The plaintext token is returned in the upload response and is required for all later job-specific operations. Token comparison uses `secrets.compare_digest`. An invalid ID/token pair returns 404 rather than revealing whether the job exists. An expired job returns 410.

The frontend stores the ID/token pair in React state. The root README tells users to keep the tab open; the capability is not persisted as a recoverable user login. Browser-downloaded files and copies already received by a client cannot be revoked by server-side expiry.

## Admission limits

The defaults in `backend/config.py` are:

| Setting         |           Default | Meaning                                               |
| --------------- | ----------------: | ----------------------------------------------------- |
| `FP_TTL`        |    86,400 seconds | Job lifetime (24 hours)                               |
| `FP_DEADLINE`   |       300 seconds | Maximum stage attempt duration                        |
| `FP_PIXELS`     |         4,000,000 | Maximum decoded image pixels                          |
| `FP_SIDE`       |          8,192 px | Maximum image dimension on either side                |
| `FP_MAX_JOBS`   |               128 | Maximum number of stored job records                  |
| `FP_PER_HOUR`   |               100 | Admissions per client identity per rolling hour       |
| `FP_FREE_BYTES` | 268,435,456 bytes | Minimum free space reserved on the storage filesystem |
| `FP_FILE_BYTES` |  16,777,216 bytes | Maximum uploaded source file size (16 MiB)            |

The API also allows at most two simultaneous upload handlers through a bounded semaphore. Geometry command JSON is limited to 8 KiB. The client identity is derived from the direct peer; when the direct peer is the private `web` service, the API accepts the `X-FP-Client-ID` header that Caddy replaces on the local request chain.

These values are initial configuration defaults, not demonstrated production capacity or an approved retention policy. Behind a shared reverse proxy, the API may see the proxy as the direct peer. `ops/STATUS.md` says shared deployments must enforce per-client quotas at trusted ingress and set the API peer budget for aggregate load. Arbitrary forwarded headers must not be trusted.

## Artifact publication

Artifacts use generated opaque names rather than user-supplied filenames. The store:

1. Creates the job directory with restrictive permissions.
2. Writes to a new temporary file using exclusive creation.
3. Flushes and `fsync`s the file.
4. Computes SHA-256 and records the byte length.
5. Renames the temporary file to its final opaque key and `fsync`s the directory.
6. Registers the artifact metadata in SQLite as part of the successful state transition.

```mermaid
flowchart TD
    A["Worker or API produces artifact"] --> B["Create job directory if needed"]
    B --> C["Write exclusive temporary file"]
    C --> D["Flush and fsync file"]
    D --> E["Calculate SHA-256 and byte length"]
    E --> F["Rename to opaque UUID key"]
    F --> G["fsync job directory"]
    G --> H["SQLite transaction<br/>register artifact + state"]
    H --> I["Authorized artifact route can resolve it"]
    F -.->|"Crash before DB commit"| J["Unreferenced file<br/>not served by API"]
```

The source image is stored as a PNG artifact at version 0. Segmentation creates `labels` and `preview` artifacts at mask version 1. Each subsequent saved mask revision creates new `labels` and `preview` records for that revision. Geometry creates `glb` and `obj` artifacts associated with the current mask revision.

Files are written before their database references are committed. A process interruption can therefore leave unreferenced files. The live API resolves files only through registered artifact rows, so those unreferenced files are not exposed through normal artifact routes.

## Expiry, cleanup and snapshots

Expiry is enforced using `expires_at`. Cleanup selects expired jobs with no active attempt, ordered by expiry, and removes the job directory and SQLite row together. The Python cleanup batch defaults to 50 and accepts a limit from 1 to 1000. Without `--apply`, the command reports eligible jobs without deleting them.

The maintenance snapshot copies a consistent SQLite view and referenced artifacts into a new destination directory on the destination filesystem. It uses one expiry cutoff, excludes expired jobs, removes worker/admission rows from the snapshot, marks running attempts as interrupted failures, copies only artifacts still referenced by the resulting snapshot, and verifies the snapshot before atomically renaming the staging directory into place.

`verify` checks SQLite integrity and foreign keys, then validates every registered artifact's UUID key, symlink status, byte length and SHA-256 digest. `restore` uses the snapshot process to populate a new destination; the destination must not already exist and must be outside the active data root.

There is no application-installed cleanup scheduler. Expired records continue to count against the job cap until cleanup is run. See [Operations](OPERATIONS.md) for the host scripts and encrypted backup flow.

### Snapshot and cleanup flow

```mermaid
flowchart TD
    A["Explicit maintenance command"] --> B{"Command"}
    B -->|"inspect / cleanup dry-run"| C["Select expired jobs<br/>without active attempts"]
    C --> D["Report eligible count"]
    B -->|"cleanup --apply"| E["Remove eligible job folders"]
    E --> F["Delete job rows<br/>artifact rows cascade"]
    B -->|"backup"| G["Copy consistent SQLite view"]
    G --> H["Drop expired rows and transient worker/admission state"]
    H --> I["Copy only referenced artifacts"]
    I --> J["Verify database and artifact hashes"]
    J --> K["Atomically publish fresh snapshot directory"]
    B -->|"restore"| L["Read existing snapshot"]
    L --> M["Verify and populate a new destination"]
```

The host backup wrapper adds `tar.gz` packaging and `age` encryption after the Python snapshot has been created. The Python maintenance command itself does not encrypt the snapshot.

## Related documentation

- [API reference](API_REFERENCE.md)
- [Architecture](architecture.md)
- [Operations](OPERATIONS.md)
