"""Private model qualification. No private paths or assets are written into Git."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import Settings
from backend.images import decode_upload, validate_labels
from backend.inference import Predictor
from training.metrics import counts, report as metric_report, structures


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_holdout(path):
    if not path:
        return None
    rows = []
    manifest = Path(path)
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    for line in manifest.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows, manifest.parent


def qualify_holdout(predictor, rows, manifest_dir):
    selected = [row for row in rows if row.get("split") in (None, "holdout", "test", "val")]
    if not selected:
        return {
            "status": "blocked",
            "missing": "manifest contains no test/holdout/val rows",
        }
    matrices = np.zeros((5, 5), dtype=np.int64)
    per_plan_structures = []
    for row in selected:
        source_key = "source" if "source" in row else "image"
        mask_key = "mask" if "mask" in row else "mask"
        source = Path(row[source_key])
        truth = Path(row[mask_key])
        if not source.is_absolute():
            source = manifest_dir / source
        if not truth.is_absolute():
            truth = manifest_dir / truth
        for key, path in (("image_sha256", source), ("mask_sha256", truth)):
            if key in row:
                actual = sha256(path)
                if actual != row[key].lower():
                    raise ValueError(f"Holdout identity mismatch: {path}")
        with Image.open(source) as image:
            predicted = predictor.predict(image)
        with Image.open(truth) as image:
            target = np.asarray(image.convert("L"), dtype=np.uint8)
        validate_labels(predicted)
        validate_labels(target)
        if target.shape != predicted.shape:
            raise ValueError(
                f"Holdout shape mismatch: source={source} target={target.shape} predicted={predicted.shape}"
            )
        matrices += counts(target, predicted)
        per_plan_structures.append(
            structures(target, predicted)
        )

    matrix_report = metric_report(matrices)
    return {
        "plan_count": len(rows),
        "matrix": matrix_report,
        "structures_per_plan": per_plan_structures,
        "boundary_tolerance_px": 2,
        "opening_iou_threshold": 0.5,
        "undefined_scores": "Absent classes have null precision, recall, F1 and IoU.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout-manifest")
    parser.add_argument("--report", required=True)
    parser.add_argument("--input-dir")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()

    started = time.perf_counter()
    predictor = Predictor.env()
    load_seconds = time.perf_counter() - started
    checkpoint = os.environ["FP_CHECKPOINT"]
    actual_sha = sha256(checkpoint)
    expected_sha = os.environ["FP_CHECKPOINT_SHA256"].lower()
    identity = predictor.identity

    input_dir = Path(args.input_dir) if args.input_dir else None
    input_results = []
    inference_times = []
    if input_dir:
        for path in sorted(input_dir.iterdir()):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix not in (".png", ".jpg", ".jpeg"):
                continue
            with path.open("rb") as stream:
                try:
                    image = decode_upload(stream, path.name, Settings(Path("/tmp")))
                except Exception as exc:
                    input_results.append(
                        {
                            "file": path.name,
                            "status": "decode_rejected",
                            "error": getattr(exc, "code", type(exc).__name__),
                        }
                    )
                    continue
            times = []
            for _ in range(args.repetitions):
                sample_started = time.perf_counter()
                mask = predictor.predict(image)
                times.append(time.perf_counter() - sample_started)
            validate_labels(mask)
            input_results.append(
                {
                    "file": path.name,
                    "source_size": list(image.size),
                    "restored_size": list(mask.shape[::-1]),
                    "dtype": str(mask.dtype),
                    "class_ids": sorted(set(mask.ravel().tolist())),
                    "first_inference_seconds": times[0],
                    "inference_seconds": {
                        "median": statistics.median(times),
                        "mean": statistics.mean(times),
                        "minimum": min(times),
                        "maximum": max(times),
                        "repetitions": args.repetitions,
                    },
                }
            )
            inference_times.extend(times)

    holdout = load_holdout(args.holdout_manifest)
    if holdout is None:
        quality = {
            "status": "blocked",
            "missing": "permissioned holdout manifest with source and mask paths",
        }
    else:
        rows, manifest_dir = holdout
        quality = qualify_holdout(predictor, rows, manifest_dir)

    report = {
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": actual_sha,
            "trusted_sha256": expected_sha,
            "digest_match": actual_sha == expected_sha,
            "identity": identity,
            "class_order": ["background", "wall", "door", "window", "floor"],
            "model_release_metadata": "Missing or not supplied: training class order, preprocessing and TTA configuration.",
        },
        "runtime": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
            "fp_preprocess": os.getenv("FP_PREPROCESS", "stretch"),
            "fp_tta": os.getenv("FP_TTA", "4"),
            "fp_device": os.getenv("FP_DEVICE", "cpu"),
            "fp_deadline": os.getenv("FP_DEADLINE", "300"),
            "load_and_warmup_seconds": load_seconds,
            "inference_seconds": {
                "median": statistics.median(inference_times) if inference_times else None,
                "mean": statistics.mean(inference_times) if inference_times else None,
                "minimum": min(inference_times) if inference_times else None,
                "maximum": max(inference_times) if inference_times else None,
            },
        },
        "inputs": input_results,
        "quality": quality,
        "missing": {
            "holdout": args.holdout_manifest is None,
            "private_plans": input_dir is None,
            "training_configuration": "Not supplied as independently trusted release metadata.",
            "peak_memory": "PS-specific/container runtime measurement required.",
            "queue_and_stage_timing": "Compose/worker job-log measurement required.",
        },
    }

    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
