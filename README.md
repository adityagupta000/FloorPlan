# FloorPlan3D

A Next.js interface and Flask API turn a floor-plan image into a reviewable segmentation and downloadable GLB/OBJ. One CPU worker loads the ResNet50 U-Net with attention, processes private SQLite jobs and publishes artifacts on a local volume. Review and correct the mask, optionally calibrate a planar distance, and set wall or hosted-opening heights. Blank height inputs retain the defaults: 2.50 m wall, 2.05 m door head, 0.85 m window sill and 2.05 m window head, all measured from finished floor level.

The review screen switches between saved editable labels and a read-only fitted
boundary outline from the same bounded fitting result used for geometry.
Completed models provide perspective, top-down orthographic, and
selected-opening front orthographic inspection views.

## Run privately with a trained checkpoint

Use Linux (or Docker on Windows/macOS), Docker Compose, and the **trusted** compatible five-class checkpoint supplied by the operator. The model is proprietary and is not part of the repository or build context. Keep the approximately 856 MB file outside the checkout and outside the `floorplan3d_jobs` volume.

Place the regular file at an operator-controlled private path, for example:

```sh
# Linux/macOS
FP_CHECKPOINT=/private/models/best_model.pth

# Windows PowerShell
$env:FP_CHECKPOINT="C:/private/models/best_model.pth"
```

Verify that it is a regular file and obtain the SHA-256 independently from the trusted model release. Verify the candidate file locally before starting Docker:

```sh
# Linux/macOS
test -f "$FP_CHECKPOINT"
sha256sum "$FP_CHECKPOINT"

# Windows PowerShell
Test-Path -PathType Leaf $env:FP_CHECKPOINT
(Get-FileHash $env:FP_CHECKPOINT -Algorithm SHA256).Hash
```

Set `FP_CHECKPOINT` to that absolute path and `FP_CHECKPOINT_SHA256` to the trusted release digest:

```sh
export FP_CHECKPOINT=/private/models/best_model.pth
export FP_CHECKPOINT_SHA256="REPLACE_WITH_TRUSTED_SHA256"
export FP_CPU_THREADS=2
docker compose up -d --build web api worker
```

PowerShell users can set the corresponding `$env:` variables, export none of them into source control, and use the same Compose command. Docker Compose mounts the file read-only at `/models/checkpoint.pth` only in the `worker` service. Compose refuses to create a missing host directory for this bind. The host file must be readable by container UID `10001`; a typical private installation uses a dedicated model group or narrowly granted ACL rather than making the checkout or `/models` directory broadly readable.

The API and web containers do not receive the checkpoint mount. The worker verifies the open file digest before deserialization, loads weights only, constructs the architecture and requires a strict state-dictionary match. A mismatch, unreadable file or missing file prevents the worker from loading the model.

Open http://localhost:3000 and check http://localhost:3000/api/v1/health/ready. Only the worker loads the checkpoint. While it is running, a server administrator with host or container privileges can read the mounted file and process memory, and can inspect private job state on the jobs volume; normal HTTP clients receive only job-scoped artifacts and public frontend assets.

Protect the host disk with supported full-disk or volume encryption, encrypt backups, and keep recovery-key custody separate from ordinary server credentials. Restore backups only with the matching trusted checkpoint and code/configuration. There is no bundled model, download, fallback weight or public model route.

## Local staging ingress

For approved loopback staging only, Compose provides Caddy on `127.0.0.1:80`
and `127.0.0.1:443`. Caddy terminates HTTPS for `https://localhost`, redirects
HTTP to HTTPS, uses its internal certificate authority and persists certificates
and Caddy configuration in `caddy_data` and `caddy_config`.

```sh
export FP_CHECKPOINT=/private/models/best_model.pth
export FP_CHECKPOINT_SHA256="REPLACE_WITH_TRUSTED_SHA256"
docker compose up -d --build
```

Then verify:

```sh
curl -kI http://localhost/
curl -kI https://localhost/api/v1/health/ready
```

The public-facing path is Caddy -> Next.js `web:3000` -> Flask `api:5000`. The
Next.js build preserves the `/api/v1/:path*` rewrite to the private API. Caddy
publishes only loopback ports 80/443 and the web host port is removed. API,
worker, SQLite, the jobs volume and Docker management stay outside public
network exposure.

Caddy replaces incoming `X-FP-Client-ID` and derives a client ID from the
socket peer for the local request chain. Flask accepts that header only when
the direct peer is the private `web` service. Direct/local requests continue
to use `127.0.0.1` or the socket peer.

Stock Caddy has no general per-client job/quota limiter in this configuration.
No public rate-limiter module or additional service is enabled. Public release
is blocked until a real staging/production hostname and an approved upstream
host, load-balancer or edge rate limiter are supplied. Until then, do not
publish ports beyond loopback and do not place this configuration on the public
internet.

The application upload limit remains 16 MiB, Flask and Waitress retain their
existing body limits, Next.js buffers 17 MiB, and Caddy limits request bodies
to 17 MiB. Command JSON remains limited to 8 KiB. Job bearer tokens remain
job-scoped and private responses use `no-store`.

## Native development

Use Python 3.12 and Node 24. From the extracted root, activate an isolated virtual environment. Install CPU Torch first to avoid pulling GPU wheels.

```sh
python -m venv .venv
. .venv/bin/activate
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r backend/requirements-model.txt
export FP_ROOT="$PWD/var"
# Set FP_CHECKPOINT and FP_CHECKPOINT_SHA256 in the worker environment.
waitress-serve --listen=127.0.0.1:5000 --threads=4 --max-request-body-size=16842752 --call backend.app:create_app
```

In a second terminal using the same environment and FP_ROOT run `python -m backend.worker`. In a third run `cd frontend && npm ci && npm run build && npm start`. The Next backend target defaults to http://127.0.0.1:5000; set API_INTERNAL_URL **during build** for a different upstream. Keep the API private. Serve the frontend through your approved TLS ingress before sending real plans.

## Verify without trained weights

```sh
pip install -r backend/requirements.txt opencv-python-headless==4.11.0.86
python -m unittest discover -v
cd frontend && npm ci && npm run typecheck && npm run build
```

From the root, with CPU Torch installed, run `python -m tests.model_smoke`. This creates a temporary untrained checkpoint and exercises the real architecture. To exercise the browser with synthetic segmentation, install Python Playwright and Chromium, set CHROMIUM to the executable, build the frontend, free ports 5000/3071, then run `python -m tests.browser_smoke`. It starts and stops its own local servers.

## Offline dataset and model qualification

Install `training/requirements.txt` in the model environment. Keep all inputs private and use fresh output directories.

```sh
python -m training.xml_to_mask /data/plans train.txt val.txt test.txt /work/dataset-v1
python -m training.compare /work/dataset-v1/manifest.jsonl "$FP_CHECKPOINT" "$FP_CHECKPOINT_SHA256" /work/comparison
# After freezing the chosen FP_PREPROCESS and FP_TTA
python -m training.confusion /work/dataset-v1/manifest.jsonl /work/final-test --split test
```

Split files contain relative plan-directory IDs. Each plan needs model.svg and exactly one reference ending in \_scaled.png. The builder defaults to the reference raster; opt into aligned variants only after registration review. Check audit.json, flags and exclusions. The converter rejects unsupported labeled geometry or ambiguous coordinate frames. Validation compares the four configurations on the same data; set acceptance thresholds independently. For an approved new training run, use `python -m training.train_old /work/dataset-v1/manifest.jsonl /work/new-training-run`. Use --imagenet for the exported trainer's pretrained initialization; it may download weights. Training never automatically scores the test set.

## Operations

```sh
python -m backend.maintenance inspect
python -m backend.maintenance verify
python -m backend.maintenance backup --destination /private/new-backup
python -m backend.maintenance restore --backup /private/new-backup --destination /private/new-volume
```

Use the intended FP_ROOT and service account. Backup/restore work on new private directories. They copy a consistent snapshot of committed, unexpired jobs, omit orphaned files, and fail previously running attempts. Restore trusted code/config and matching model independently. A backup can block writers; drain for large volumes. Switch volumes only after verification and approval. For approved expired-data deletion use `python -m backend.maintenance cleanup --apply`. There is no scheduled cleanup. Do not store backups in the same failure domain as the service if retention is promised.

## Private snapshots, encrypted backups and cleanup

Backups use the existing `floorplan3d` Compose project and `floorplan3d_jobs`
named volume. A one-off maintenance container uses the existing
`floorplan3d-api` image and UID `10001`. Confirm `/data/jobs.sqlite` exists
before running maintenance:

```sh
docker run --rm \
  --user 10001:10001 \
  --mount type=volume,source=floorplan3d_jobs,target=/data \
  -e FP_ROOT=/data \
  floorplan3d-api \
  sh -c 'test -f /data/jobs.sqlite'
```

The backup script accepts an operator-provided age recipient and destination:

```sh
export FLOORPLAN_AGE_RECIPIENT='age1...'
export FLOORPLAN_BACKUP_DESTINATION=/var/backups/floorplan3d/phase3
sudo -E /opt/floorplan3d/ops/backup.sh
```

Install `age` and `flock` on the maintenance host. The script uses umask `077`,
private staging outside the jobs volume, a host lock shared with cleanup,
and atomic publication of `<destination>.age`. It removes plaintext staging
on success, failure and catchable interruption. The lock-backed next run
removes leftover owned staging directories from hard termination.

Keep the age private identity on an authorized separate recovery host, never
in production. Decrypt and restore only with:

```sh
mkdir -m 700 /private/recovery
age --decrypt --output /private/recovery/snapshot.tar.gz backup.age
tar -C /private/recovery -xzf /private/recovery/snapshot.tar.gz
export FP_ROOT=/private/recovery/snapshot
python -m backend.maintenance verify
python -m backend.maintenance restore \
  --backup /private/recovery/snapshot \
  --destination /private/recovery/restored-volume
FP_ROOT=/private/recovery/restored-volume python -m backend.maintenance verify
```

The restore destination must not exist. Verify artifact hashes, foreign keys,
saved settings, mask revision, bearer ownership and expiry on the disposable
copy before considering host-loss recovery successful.

Inspect or dry-run cleanup before applying:

```sh
python -m backend.maintenance inspect
python -m backend.maintenance cleanup
sudo /opt/floorplan3d/ops/cleanup.sh
sudo /opt/floorplan3d/ops/cleanup.sh --apply
```

Use a host cron entry or systemd timer that invokes `cleanup.sh`. The existing
24-hour job TTL remains unchanged. Cleanup selects at most 50 expired jobs
whose attempt is NULL, preserves active attempts and valid jobs, and logs only
counts/status. Private job IDs and bearer tokens are never logged. Backup
pruning is intentionally disabled; configure retention independently and only
after a retention policy is approved.

Read [ops/STATUS.md](ops/STATUS.md) for verified behavior, design defaults, known limits and remaining signoff. The original six-phase specification is in [docs/README.md](docs/README.md).

## Phase 5 staging qualification

The runtime-tested source revision is `51c5f5bc5047db1270a5dd64a2cabd80c6058adf`.
The existing `floorplan3d` Compose project now supplies the Phase 4 model
identity to API readiness. The staged API, worker and web images were rebuilt;
the existing Caddy image was reused. No production deployment or public
ingress was exercised.

The real sample completed through the staging API, and its GLB/OBJ downloads
matched the stored artifact sizes and SHA-256 values. The frontend now
generates a per-request nonce-based CSP in `frontend/proxy.ts`; Caddy no longer
sends a CSP. Header nonce matching and browser hydration passed with no CSP
violations or React error #412, and selecting the real sample enabled upload.
The synthetic browser smoke passed separately, using a Windows-only test
adapter for unsupported directory `fsync`; it is not storage-durability
evidence.

See [docs/release.md](docs/release.md) for image identities, stage timings,
test results, recovery evidence and unverified release gates. The disposition
remains **HOLD** pending the listed blockers and explicit production approval.
