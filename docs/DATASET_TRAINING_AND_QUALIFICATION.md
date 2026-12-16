# Dataset, training and model qualification

- [Dataset inputs](#dataset-inputs) · [SVG annotation support](#svg-annotation-support) · [Dataset build and audit](#dataset-build-and-audit)
- [Training script](#training-script) · [Metrics and evaluation](#metrics-and-evaluation) · [Model comparison and qualification](#model-comparison-and-qualification)
- [Current qualification gap](#current-qualification-gap) · [Related documentation](#related-documentation)

> The repository contains utilities for preparing labeled floor-plan data, training the segmentation architecture and evaluating model checkpoints. It does not contain the private training data or the runtime checkpoint.

## Dataset inputs

The dataset builder in `training/xml_to_mask.py` expects a directory per plan group. Each plan directory must contain:

- `model.svg` — labeled vector annotations.
- Exactly one image whose filename ends in `_scaled.png` — the reference raster for the plan.
- Optional other PNG/JPEG images, which are ignored by default unless `--aligned-variants` is supplied.

Three text files identify the plan-directory IDs assigned to `train`, `val` and `test`. IDs are relative to the dataset root. A group cannot be assigned to more than one split.

The default builder uses the `_scaled.png` reference raster. The optional `--aligned-variants` mode uses other raster variants only when they are available; it rejects orientation or aspect-ratio conditions that indicate registration may be required. It does not perform image registration.

## SVG annotation support

`training/svg_to_xml.py` parses labeled SVG polygons into source-raster coordinates. It recognizes classes from SVG group/class names:

- `Wall`
- `Door`
- `Window`
- Any class token beginning with `space` is interpreted as `Floor`.

Supported transform operations are `matrix`, `translate`, `scale` and `rotate`. The parser maps the SVG `viewBox` (or width/height coordinate frame) to the supplied reference-raster size. It rejects unsupported coordinate syntax, invalid or out-of-bounds polygons, ambiguous aspect-ratio mappings and labeled SVG shapes other than polygons. Labeled `path`, `rect`, `line`, `polyline`, `use`, `ellipse` and `circle` elements are not supported by this parser.

The converter can also write an XML annotation file from the parsed polygons. Dataset conversion uses these polygons to produce the numeric segmentation mask.

## Dataset build and audit

Example from the root directory:

```sh
python -m training.xml_to_mask \
  /data/plans \
  train.txt val.txt test.txt \
  /work/dataset-v1
```

The destination must be new and outside the source dataset directory. The builder writes:

| Output                               | Contents                                                                              |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| `images/{split}/{group}/...png`      | RGB image files                                                                       |
| `masks/{split}/{group}/..._mask.png` | One-channel class-ID masks                                                            |
| `annotations/{group}/annotation.xml` | Converted polygon annotations                                                         |
| `manifest.jsonl`                     | Per-image paths, split/group IDs, hashes, dimensions and label audit fields           |
| `audit.json`                         | Group/image totals, split-list hashes, class histograms and near-duplicate candidates |

The generated mask uses class IDs from `backend.images.NAMES`. Wall annotations are rasterized with a four-pixel outline before polygon fill. Class layers are applied in the order floor, wall, door and window, so later classes take precedence where annotations overlap. Door/window connected components smaller than 25 pixels are removed and their counts/pixel totals are recorded in the manifest.

The builder rejects an exact raster or SVG hash appearing across different splits. It also records near-duplicate candidates using small downsampled, rotation-aware image signatures; candidates are listed for review rather than automatically removed. The output manifest contains SHA-256 values for generated images and masks and source SVG/raster identities.

Keep the source data, generated data, annotations and reports private. The ignore rules exclude training data, datasets, model weights and output directories from the Docker build context and Git.

```mermaid
flowchart TD
    A["Plan directories + split ID files"] --> B["Read model.svg and reference raster"]
    B --> C["Parse supported SVG classes and transforms"]
    C --> D["Rasterize five-class label mask"]
    D --> E["Check dimensions, labels and split leakage"]
    E --> F["Write split images, masks and annotation XML"]
    F --> G["Write manifest.jsonl + audit.json"]
    G --> H["Training script verifies manifest hashes"]
    H --> I["Train on train split; validate on val split"]
    G --> J["Compare stretch/fit × one/four rotations on val"]
    J --> K["Write comparison.json"]
    G --> L["confusion.py can evaluate val, test or holdout"]
    L --> M["Per-image metrics, aggregate report and samples"]
```

The diagram shows available tooling, not a claim that each stage has been run for the supplied checkpoint. In the recorded handoff, the permissioned holdout evaluation and trained-model quality gate remain blocked.

## Training script

`training/train_old.py` trains the same `ResNet50_UNet_Attention` architecture used by runtime inference. The script reads the generated manifest, verifies image/mask digests and verifies that the train/validation dataset membership matches the manifest.

Example:

```sh
python -m training.train_old /work/dataset-v1/manifest.jsonl /work/new-training-run
```

Optional arguments:

| Argument     | Default | Behavior                                                                                |
| ------------ | ------: | --------------------------------------------------------------------------------------- |
| `--seed`     |      42 | Seeds Python, NumPy and Torch                                                           |
| `--epochs`   |      50 | Maximum number of training epochs                                                       |
| `--imagenet` |     off | Initialize the ResNet50 encoder from torchvision ImageNet weights; may download weights |

The current script uses 512 x 512 `stretch` preprocessing. Training augmentation applies synchronized horizontal and vertical flips and a random rotation to image and mask; image-only color jitter is also applied. The active training configuration is:

| Setting                 | Value in the script                                                               |
| ----------------------- | --------------------------------------------------------------------------------- |
| Batch size              | 4                                                                                 |
| Data-loader workers     | 4                                                                                 |
| Maximum epochs          | 50 by default; configurable with `--epochs`                                       |
| Seed                    | 42 by default; configurable with `--seed`                                         |
| Class weights (IDs 0–4) | `[0.5, 3.0, 3.5, 5.0, 1.0]`                                                       |
| Objective               | Weighted cross-entropy + Dice + `0.2 ×` boundary loss + `0.3 ×` window-class loss |
| Optimizer               | AdamW, learning rate `1e-4`, weight decay `1e-4`                                  |
| Scheduler               | `ReduceLROnPlateau`, factor `0.5`, patience `3`                                   |
| Early stopping          | Validation Dice, patience `10`                                                    |
| Gradient clipping       | Maximum gradient norm `1.0`                                                       |

The file also defines a `FocalLoss` class, but the active training loop uses weighted cross-entropy as its criterion; the focal-loss class is not used by that loop. The best checkpoint is saved by validation Dice score.

Training output includes `configuration.json`, `best_model.pth`, training-history JSON, a training-history plot and prediction comparison images saved every five epochs. The script uses train and validation data; it does not automatically score the test split at the end. Final evaluation is a separate command.

The script filename is `train_old.py`; the documentation does not assume that a newer trainer exists outside the supplied export.

## Metrics and evaluation

`training/metrics.py` computes a 5 x 5 confusion matrix and reports:

- Per-class support, predicted count, precision, recall, F1 and IoU.
- Overall pixel accuracy, macro F1, foreground F1, foreground IoU and weighted F1.
- Boundary precision and recall for walls, doors and windows using a two-source-pixel tolerance.
- Door/window connected-component matching at IoU 0.5, with true-positive, false-positive and false-negative counts.

`training/confusion.py` evaluates a chosen manifest split. It verifies that image and mask paths remain within the manifest directory and that file digests match the manifest. It writes per-image JSONL, a summary report with p50/p95 inference latency and peak process RSS, and up to 12 prediction preview images when the prediction differs from the target.

Example:

```sh
python -m training.confusion /work/dataset-v1/manifest.jsonl /work/final-test --split test
```

The supported split choices are `val`, `test` and `holdout`; the default is `val`. Runtime checkpoint and inference settings are supplied through the `Predictor.env()` environment variables.

## Model comparison and qualification

`training/compare.py` evaluates four candidate inference configurations on the validation split:

| Candidate | Preprocessing | Rotation passes |
| --------- | ------------- | --------------: |
| 1         | `stretch`     |               1 |
| 2         | `stretch`     |               4 |
| 3         | `fit`         |               1 |
| 4         | `fit`         |               4 |

Example:

```sh
python -m training.compare \
  /work/dataset-v1/manifest.jsonl \
  "$FP_CHECKPOINT" \
  "$FP_CHECKPOINT_SHA256" \
  /work/comparison
```

The output directory must not already exist. The script writes individual candidate evaluation output and `comparison.json`. It explicitly does not select a release candidate automatically; selection and acceptance thresholds remain an operator/model-owner decision.

`ops/qualify_model.py` performs private runtime/model qualification. It can record checkpoint digest and identity, load/warm-up time, per-input inference timings, output shape/class information and optional holdout metrics. The report destination is operator supplied. The report includes the checkpoint path and host/runtime details, so keep the report private. If a holdout manifest is absent, the quality section is recorded as blocked.

Example with runtime variables already set:

```sh
python ops/qualify_model.py \
  --input-dir /private/qualification/plans \
  --repetitions 5 \
  --report /private/qualification/report.json
```

Add `--holdout-manifest /private/qualification/holdout/manifest.jsonl` only when that dataset is authorized for this use and its image/mask pairing and class order have been independently checked. The utility reports missing training-release metadata and missing peak-memory measurement; it does not supply those missing pieces itself.

## Current qualification gap

`ops/STATUS.md` reports that the supplied real checkpoint was hash-verified outside the checkout and loaded successfully with strict state matching. However, the same status handoff says:

- No permissioned holdout manifest with source images and aligned canonical-source class-ID masks was supplied.
- Training class-order metadata was not independently trusted through a signed training configuration or release record.
- Holdout quality therefore remained blocked.
- Real-world accuracy, false-accept/false-reject rates and target-host throughput are not established.

The existence of metric code, training scripts or a successfully loaded checkpoint is not evidence of model quality. Do not publish accuracy claims or describe the model as independently validated without the missing permissioned evaluation and trusted release metadata.

## Related documentation

- [Model and inference](MODEL_AND_INFERENCE.md)
- [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md)
- [Operations](OPERATIONS.md)
- [Testing and current status](TESTING_AND_STATUS.md)
