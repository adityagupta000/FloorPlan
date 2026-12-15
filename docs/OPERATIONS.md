# Operations and deployment

- [Runtime requirements](#runtime-requirements) · [Compose services](#compose-services) · [Checkpoint setup](#checkpoint-setup)
- [Configuration](#configuration) · [Local ingress and access](#local-ingress-and-access) · [Security boundaries](#security-boundaries)
- [Health and supervision](#health-and-supervision) · [Backup and restore](#backup-and-restore) · [Cleanup](#cleanup)
- [Deployment status](#deployment-status) · [Related documentation](#related-documentation)

> The operational commands and constraints present in the supplied README, Compose file, backend and `ops/` scripts.

## Runtime requirements

The provided container definitions use:

| Area | Runtime |
| --- | --- |
| Backend/API | Python 3.12 slim |
| Worker | Python 3.12 slim with CPU Torch 2.10.0 and torchvision 0.25.0 |
| Frontend | Node.js 24 Bookworm slim |
| Frontend framework | Next.js 16, React 19, TypeScript 5.9 |
| API server | Waitress 3.0.2 |
| Local ingress | Caddy 2.10.2 Alpine |
| Persistence | SQLite on a Docker named volume or private local directory |

Native development instructions in the root README use Python 3.12 and Node 24. The model checkpoint and private training data are operator supplied; they are not part of the repository export.

## Compose services

`compose.yaml` defines four services:

| Service | Image/build | Role | Host exposure |
| --- | --- | --- | --- |
| `api` | `backend/Dockerfile`, target `api` | Flask/Waitress API; mounts `jobs` at `/data` | No host port mapping |
| `worker` | `backend/Dockerfile`, target `worker` | CPU model inference and geometry worker; mounts `jobs` and the checkpoint | No host port mapping |
| `web` | `frontend/Dockerfile` | Next.js application; rewrites `/api/v1/*` to `api:5000` | No host port mapping in the supplied file |
| `caddy` | `caddy:2.10.2-alpine` | Local HTTPS ingress and reverse proxy to `web:3000` | `127.0.0.1:80`, `127.0.0.1:443` TCP and UDP |

The named volumes are `jobs`, `caddy_data` and `caddy_config`. The Caddy volumes persist internal certificates and Caddy configuration. The backend job database and artifacts are stored in the `jobs` volume.

For the full local staging stack, the root README starts all services with:

```sh
docker compose up -d --build
```

Caddy is then available only on the host loopback interface. The root README also describes starting `web`, `api` and `worker` and browsing to `http://localhost:3000`; the supplied Compose file does not publish port 3000 on `web`. This docs set follows the actual Compose port mappings rather than assuming an unconfigured host mapping.

### Compose runtime topology

```mermaid
flowchart TB
    subgraph Host["Single-host Docker Compose"]
        Caddy["Caddy 2.10.2<br/>127.0.0.1:80 / 443"] --> Web["Next.js web<br/>container port 3000"]
        Web -->|"API_INTERNAL_URL"| API["Flask + Waitress API<br/>container port 5000"]
        API --> Jobs["Named volume: jobs<br/>/data/jobs.sqlite + job files"]
        Worker["Worker supervisor<br/>CPU inference + geometry"] --> Jobs
        Worker -->|"read-only bind mount"| Model["Host checkpoint<br/>/models/checkpoint.pth"]
        Caddy --- Certs["caddy_data + caddy_config"]
    end
```

The diagram is the supplied Compose topology; it is not a public production design. The published Caddy ports are bound to `127.0.0.1`, and there is no host-published API or web port.

## Checkpoint setup

The checkpoint is approximately 856 MB according to the root README. Keep it outside the source checkout and outside the jobs volume. Supply an absolute host path and a digest obtained independently from the trusted model release.

Linux/macOS example:

```sh
export FP_CHECKPOINT=/private/models/best_model.pth
export FP_CHECKPOINT_SHA256="<trusted-sha256>"
export FP_CPU_THREADS=2
```

Windows PowerShell example:

```powershell
$env:FP_CHECKPOINT="C:/private/models/best_model.pth"
$env:FP_CHECKPOINT_SHA256="<trusted-sha256>"
$env:FP_CPU_THREADS="2"
```

Compose requires `FP_CHECKPOINT` and `FP_CHECKPOINT_SHA256`. It binds the file read-only to `/models/checkpoint.pth` inside the worker only. The host path must be a regular file and readable by container UID 10001. The API and web services do not receive the checkpoint mount.

The worker verifies the SHA-256 before loading the state dictionary. Do not rely on a filename or a digest copied from an untrusted source as proof of checkpoint identity.

## Configuration

`backend/config.py` accepts the following `FP_` environment variables, using the field name in uppercase:

| Variable | Default | Meaning |
| --- | ---: | --- |
| `FP_ROOT` | `<cwd>/var` natively; `/data` in containers | Absolute private data directory |
| `FP_TTL` | `86400` | Job lifetime in seconds |
| `FP_DEADLINE` | `300` | Stage attempt deadline in seconds |
| `FP_PIXELS` | `4000000` | Maximum decoded image pixels |
| `FP_SIDE` | `8192` | Maximum source image dimension |
| `FP_MAX_JOBS` | `128` | Maximum stored jobs |
| `FP_PER_HOUR` | `12` | Admissions per client identity in one hour |
| `FP_FREE_BYTES` | `268435456` | Minimum filesystem free-space reserve |
| `FP_FILE_BYTES` | `16777216` | Maximum uploaded file size in bytes |

The supplied Compose file explicitly maps `FP_TTL`, `FP_DEADLINE` and `FP_MODEL_ID` to the API; it maps `FP_TTL`, `FP_DEADLINE`, `FP_PREPROCESS`, `FP_TTA`, `FP_CHECKPOINT`, `FP_CHECKPOINT_SHA256` and `OMP_NUM_THREADS` to the worker. Additional backend limits require extending the Compose environment mapping or setting the values for native processes.

Model variables used by the worker include:

| Variable | Default / accepted values | Meaning |
| --- | --- | --- |
| `FP_CHECKPOINT` | Required | Checkpoint path |
| `FP_CHECKPOINT_SHA256` | Required | Trusted checkpoint digest |
| `FP_PREPROCESS` | `stretch`; or `fit` | 512 x 512 preprocessing policy |
| `FP_TTA` | `4`; or `1` | Number of exact rotation passes |
| `FP_DEVICE` | `cpu` in `Predictor.env()` | PyTorch device when supplied to the process |
| `FP_MODEL_ID` | Current Compose default is the verified `sha:stretch:4:cpu` identity | Expected model identity checked by API readiness |
| `FP_CPU_THREADS` | `2` in Compose | Mapped to `OMP_NUM_THREADS` |

If the checkpoint, preprocessing policy, TTA value or device changes, update the expected `FP_MODEL_ID` to the exact identity reported by the worker. The current Compose file does not explicitly pass `FP_DEVICE`; the standard worker path uses its CPU default.

The frontend reads `API_INTERNAL_URL` when the Next.js configuration is evaluated. The Dockerfile sets it to `http://api:5000` at build and runtime. For native development, the root README says the default backend destination is `http://127.0.0.1:5000` and that a different `API_INTERNAL_URL` must be supplied during build.

## Local ingress and access

The Caddy configuration:

- Redirects `http://localhost` to `https://localhost`.
- Uses Caddy's internal certificate authority for the localhost site.
- Limits request bodies to 17 MB.
- Adds HSTS, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy` and a Content Security Policy.
- Removes the `Server` response header.
- Replaces any incoming `X-FP-Client-ID` with the socket peer host before proxying to the web service.

The Caddy site binds only to loopback ports through Compose. This is a local staging path, not a public-domain HTTPS setup.

**Known staging UI issue:** `ops/STATUS.md` records that the current Caddy policy's `script-src 'self'` blocks inline Next.js scripts, leading to React error #412 and an unhydrated UI with upload disabled. The API path was tested separately, but the HTTPS browser UI was not usable in the recorded staging run. Do not treat successful API calls as proof that the full browser flow works behind this Caddy policy.

## Security boundaries

- Uploads accept PNG/JPEG only, one file per job, up to 16 MiB. Decoded images are checked for format, pixel/side limits and multiple frames; EXIF orientation is applied and transparency is flattened to white.
- Job access uses a random bearer capability. The database stores a digest, and all job status, openings, mask and artifact requests require that capability.
- Responses are `no-store`; private artifacts are delivered through authorized API routes.
- The checkpoint is read-only and mounted only in the worker. However, an administrator with host/container privileges can inspect the mounted file, worker memory and private job volume.
- Caddy is configured for localhost only. There is no general per-client rate-limiter module or extra rate-limiting service enabled in this configuration.
- The API's `FP_PER_HOUR` quota is based on the client identity visible to the API. Behind a shared proxy, the proxy may appear as one peer; shared deployments need a trusted upstream per-client limiter and must not accept arbitrary forwarded identity headers.
- Host disk/volume encryption, protected backup destination, recovery-key custody and ingress log scrubbing are operator responsibilities.
- No telemetry destination or operator alert delivery destination is enabled in the supplied configuration.

## Health and supervision

- `GET /api/v1/health/live` confirms that the Flask application is responding.
- `GET /api/v1/health/ready` checks that the worker row exists, that its model identity matches `FP_MODEL_ID` when configured, that the worker heartbeat is recent or an active stage is still within its deadline, and that the configured free-space reserve remains available.
- The worker supervisor serializes itself with a lock in the data root and restarts a child after detected deadline/heartbeat failures. A killed attempt is recorded as failed/interrupted; users must start a new explicit job.

Readiness is not a complete monitoring or alerting system. `ops/STATUS.md` recommends external monitoring for repeated 503s, low disk, failed jobs and queue age. No external alert delivery is configured by this export.

## Backup and restore

The Python maintenance commands are explicit and do not register a scheduler:

```sh
python -m backend.maintenance inspect
python -m backend.maintenance verify
python -m backend.maintenance backup --destination /private/new-backup
python -m backend.maintenance restore --backup /private/new-backup --destination /private/new-volume
```

The destination must be new and outside the active data root. Backup snapshots committed, unexpired jobs and only their registered artifacts. It resets active attempts in the snapshot to failed/interrupted and validates the resulting database and files. Restore writes to a fresh destination; trusted code/configuration and the matching checkpoint must be restored independently.

`ops/backup.sh` is the host wrapper for encrypted Compose backups. It requires:

- `age` and `flock` on the maintenance host.
- `FLOORPLAN_AGE_RECIPIENT` supplied by the operator.
- `FLOORPLAN_BACKUP_DESTINATION` or its default `/var/backups/floorplan3d`.
- Access to the `floorplan3d_jobs` volume and `floorplan3d-api` image used by the script.

Example:

```sh
export FLOORPLAN_AGE_RECIPIENT='age1...'
export FLOORPLAN_BACKUP_DESTINATION=/var/backups/floorplan3d/phase3
sudo -E /opt/floorplan3d/ops/backup.sh
```

The wrapper uses umask 077, a private staging directory outside the jobs volume, the shared maintenance lock and age encryption. The output is an encrypted `.age` archive. It does not prune prior backups or configure off-host retention.

The recorded Phase 5 handoff says disposable backup/restore and cleanup drills passed, but the operator age recipient and separate backup destination were not configured. No live backup or host-loss recovery is claimed.

### Encrypted backup and recovery path

```mermaid
flowchart TD
    A["Operator runs ops/backup.sh"] --> B["Acquire shared maintenance lock"]
    B --> C["Run maintenance snapshot against jobs volume"]
    C --> D["Copy committed, unexpired DB rows and referenced artifacts"]
    D --> E["Verify snapshot"]
    E --> F["Create tar.gz in private staging directory"]
    F --> G["Encrypt archive with age recipient"]
    G --> H["Atomically publish .age file"]
    H --> I["Plaintext staging removed"]
    I --> J["Operator transfers and retains encrypted archive"]
    J --> K["On recovery: decrypt on recovery host"]
    K --> L["Restore to a new private destination"]
    L --> M["Run verify and inspect restored data"]
```

The script does not configure off-host transfer, retention pruning, a recovery identity or a scheduled backup job. Those remain operator decisions and are not established by the existence of this flow.

## Cleanup

The Python command supports dry-run and apply modes:

```sh
python -m backend.maintenance inspect
python -m backend.maintenance cleanup
python -m backend.maintenance cleanup --apply
```

The host wrapper is dry-run by default:

```sh
sudo /opt/floorplan3d/ops/cleanup.sh
sudo /opt/floorplan3d/ops/cleanup.sh --apply
```

The host wrapper and backup wrapper serialize through `/var/lock/floorplan3d-maintenance.lock`. Cleanup removes at most 50 eligible expired jobs by default; active attempts are excluded. Backup pruning is disabled. The supplied project does not install a cron job or systemd timer. The root README says an operator may configure a host cron entry or systemd timer after approving a cleanup policy; this is not preconfigured behavior.

## Deployment status

The source handoff in `ops/STATUS.md` records a Phase 5 staging disposition of **HOLD** dated 2026-12-15. The staged API completed one real sample through upload, segmentation, review-state retrieval, geometry and protected GLB/OBJ downloads. The recorded HTTPS browser UI remained blocked by the CSP issue described above.

The handoff states that public ingress, proxy-chain security, rate limits, certificate renewal, host scheduling/alerts and production behavior remain unverified. No production deployment, public exposure, release, cutover or PR creation was performed in the recorded work. See [Testing and current status](TESTING_AND_STATUS.md) for the dated evidence and remaining gates.

## Related documentation

- [Architecture](ARCHITECTURE.md)
- [Jobs and storage](JOBS_AND_STORAGE.md)
- [Model and inference](MODEL_AND_INFERENCE.md)
- [Testing and current status](TESTING_AND_STATUS.md)
