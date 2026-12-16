# Model and inference

- [Model architecture](#model-architecture) · [Class mapping](#class-mapping) · [Preprocessing](#preprocessing) · [Prediction and TTA](#prediction-and-tta)
- [Checkpoint loading](#checkpoint-loading) · [Worker execution](#worker-execution) · [Qualification boundary](#qualification-boundary) · [Related documentation](#related-documentation)

> The inference path implemented by `backend/model.py`, `backend/inference.py` and `backend/worker.py`.

## Model architecture

The runtime model is `ResNet50_UNet_Attention` in `backend/model.py`. It uses a torchvision ResNet50 encoder, a U-Net-style upsampling decoder and attention gates on the encoder skip connections. The final `1 x 1` convolution produces five class logits.

The model is constructed with `num_classes=5`. The code uses the same architecture for runtime inference and the training script. Runtime loading passes `weights=None` to the architecture constructor because the checkpoint supplies the trained state dictionary.

## Class mapping

The class IDs are a shared contract between the model, mask files, browser editor, dataset converter and geometry builder.

|  ID | Class      | Meaning in the application                    |
| --: | ---------- | --------------------------------------------- |
|   0 | Background | Pixels not assigned to a modeled plan element |
|   1 | Wall       | Wall regions                                  |
|   2 | Door       | Door/opening regions                          |
|   3 | Window     | Window/opening regions                        |
|   4 | Floor      | Floor regions                                 |

Masks are one-channel 8-bit PNG images whose pixel values are these numeric IDs. The colorized preview is a separate artifact; it must not be submitted as the editable label mask.

## Preprocessing

`backend/preprocessing.py` converts an image to RGB and prepares a 512 x 512 white canvas. The predictor accepts two policies:

| Policy    | Behavior                                                                                                    | Trade-off                                                  |
| --------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `stretch` | Resize the entire source to 512 x 512                                                                       | Fills the input square but changes the source aspect ratio |
| `fit`     | Resize while preserving aspect ratio so the longest side is 512 px, then center on a white 512 x 512 canvas | Preserves source proportions but introduces white padding  |

The transform records the original source dimensions and the occupied region in the 512 x 512 canvas. The predicted mask is cropped to that region and resized back to the original source dimensions using nearest-neighbor resampling. The output therefore returns to the source image orientation and resolution.

After resizing, the image tensor is normalized using ImageNet channel statistics:

- Mean: `[0.485, 0.456, 0.406]`
- Standard deviation: `[0.229, 0.224, 0.225]`

The upload decoder separately applies EXIF orientation correction and composites transparency over white before storing the source as PNG.

## Prediction and TTA

The predictor supports one or four exact quarter-turn passes (`FP_TTA=1` or `FP_TTA=4`). For each pass, it rotates the normalized input by 0, 90, 180 or 270 degrees as configured, runs inference, resizes logits to 512 x 512, applies softmax, inverse-rotates the probabilities and accumulates them. The final class map is the `argmax` across the averaged probability scores.

Inference runs under `torch.inference_mode()`. The predictor validates that model output has shape `(1, 5, H, W)` and contains only finite values. The restored mask is validated as a 2D uint8 array with class IDs 0 through 4.

```mermaid
flowchart TD
    A["Validated source image"] --> B["EXIF orientation and RGB conversion"]
    B --> C["Prepare 512 × 512 canvas<br/>stretch or fit"]
    C --> D["ImageNet normalization"]
    D --> E{"TTA passes"}
    E -->|"1"| F["One model inference"]
    E -->|"4"| G["Rotate 0° / 90° / 180° / 270°"]
    G --> H["Run model for each rotation"]
    F --> I["Resize logits to 512 × 512"]
    H --> I
    I --> J["Softmax and inverse-rotate probabilities"]
    J --> K["Accumulate class probabilities"]
    K --> L["Argmax to class-ID mask"]
    L --> M["Crop fitted region and restore source size"]
    M --> N["Validate class IDs and mask shape"]
    N --> O["Worker saves labels + color preview"]
```

For `FP_TTA=1`, the single pass proceeds directly to probability accumulation; the four-rotation path inverse-rotates each pass before combining the scores.

The standard Compose worker uses CPU Torch and defaults to:

| Setting          | Default                                 |
| ---------------- | --------------------------------------- |
| `FP_PREPROCESS`  | `stretch`                               |
| `FP_TTA`         | `4`                                     |
| Device           | `cpu`                                   |
| `FP_CPU_THREADS` | `2` threads passed as `OMP_NUM_THREADS` |

`FP_TTA` and preprocessing are constrained by `Predictor.load` to the supported values. The worker loads the predictor once at process startup and reuses it for subsequent jobs.

## Checkpoint loading

The trained checkpoint is proprietary and is not included in the source export or Docker build context. It must be supplied by the operator as a regular file outside the checkout and outside the jobs volume.

The worker requires:

- `FP_CHECKPOINT`: path to the mounted checkpoint file.
- `FP_CHECKPOINT_SHA256`: trusted SHA-256 digest supplied independently from the model release.

`Predictor.load` hashes the open file and rejects a mismatch before loading weights. It then calls `torch.load(..., weights_only=True)`, accepts either a top-level state dictionary or a `model_state_dict` entry, and uses `load_state_dict(..., strict=True)`. Missing, unreadable, mismatched or structurally incompatible weights prevent the model from loading. The model is moved to the configured device, set to evaluation mode and warmed up with a small synthetic image before the predictor is returned.

Compose mounts the checkpoint read-only at `/models/checkpoint.pth` into the worker only. The API and web containers do not receive that mount. The worker container checks that the configured host file exists and is readable by UID 10001 before starting.

The model identity is constructed as:

```text
<checkpoint-sha256>:<preprocess-policy>:<rotation-count>:<device>
```

The API readiness route compares the worker's reported identity with `FP_MODEL_ID` when that environment variable is set. If checkpoint, preprocessing, TTA or device changes, the expected identity must match the worker identity.

The current Compose default identity recorded in `compose.yaml` and `ops/STATUS.md` is:

```text
bd08440399f022326bbe4f88524bab97ac5bed4f5f03a84b011ecbf6cecab9ed:stretch:4:cpu
```

Treat this as the expected identity for that recorded configuration, not as a substitute for independently verifying the checkpoint digest against the trusted model release.

## Worker execution

The worker claims `segment_queued` and `geometry_queued` jobs from SQLite. Segmentation reads the source artifact, predicts a mask, rejects empty/unusable results and stores `labels` plus a color `preview`. A successful segmentation ends in `review` and adds the `review_segmentation` warning so the frontend can keep human review in the workflow.

Geometry jobs read the current labels and saved parameters, build the scene and store both GLB and OBJ artifacts. A completed attempt changes the state to `completed`. Exceptions are reduced to machine-readable error codes in the job record; logs include the job ID, stage, exception type and outcome.

The parent supervisor starts a child worker, holds a host-local lock and checks worker heartbeat and active attempt deadlines. It terminates/restarts a child that is overdue or appears stalled. A killed/interrupted attempt is marked failed and requires a new explicit job action; work is not silently resumed from a partial model output.

## Qualification boundary

A successful checkpoint hash check proves that the loaded file matches the supplied digest. It does not prove that the model is accurate for real floor plans. `ops/STATUS.md` records that a permissioned holdout manifest and independently trusted training class-order metadata were not available for the recorded model qualification. It explicitly states that the holdout-quality gate remained blocked.

The model smoke test uses an untrained synthetic checkpoint to exercise architecture construction and inference. It is not evidence of trained-model quality. See [Dataset, training and qualification](DATASET_TRAINING_AND_QUALIFICATION.md) and [Testing and current status](TESTING_AND_STATUS.md).

## Related documentation

- [Architecture](architecture.md)
- [Geometry and measurements](GEOMETRY_AND_MEASUREMENTS.md)
- [Dataset, training and qualification](DATASET_TRAINING_AND_QUALIFICATION.md)
- [Operations](OPERATIONS.md)
