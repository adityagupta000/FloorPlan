# FloorPlan3D

A Next.js interface and Flask API turn a floor-plan image into a reviewable segmentation and downloadable GLB/OBJ. One CPU worker loads the ResNet50 U-Net with attention, processes private SQLite jobs and publishes artifacts on a local volume. Review and correct the mask, optionally calibrate a planar distance, and set wall or hosted-opening heights. Blank height inputs retain the defaults: 2.50 m wall, 2.05 m door head, 0.85 m window sill and 2.05 m window head, all measured from finished floor level.

The review screen switches between saved editable labels and a read-only fitted
boundary outline from the same bounded fitting result used for geometry.
Completed models provide perspective, top-down orthographic, and
selected-opening front orthographic inspection views.

## Run locally with your checkpoint

Use Linux (or Docker on Windows/macOS), Docker Compose, and a **trusted** compatible five-class checkpoint. Obtain its SHA-256 from your trusted model release. The original training export uses a dictionary containing model_state_dict. Keep the file outside this source tree, readable by container UID 10001. There is no bundled model or inference fallback.

```sh
export FP_CHECKPOINT=/absolute/path/to/best_model.pth
export FP_CHECKPOINT_SHA256="REPLACE_WITH_TRUSTED_SHA256"
docker compose up --build
```

Replace both placeholders. Open http://localhost:3000 and check http://localhost:3000/api/v1/health/ready. If the worker stays unready, check its logs for mismatched weights or storage permissions. The default is four rotations and legacy stretch preprocessing; validation can select fit or one pass. The model is loaded only in the worker. Compose's named volume persists jobs. Frontend and API deploy together; the old filename API is retired.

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

Read [ops/STATUS.md](ops/STATUS.md) for verified behavior, design defaults, known limits and remaining signoff. The original six-phase specification is in [docs/README.md](docs/README.md).
