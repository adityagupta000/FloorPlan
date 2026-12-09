"""Evaluate the shipped predictor on immutable, source-space labels."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
import numpy as np
from PIL import Image
from backend.images import read_mask, render_labels
from backend.inference import Predictor
from .metrics import counts, report, structures


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def evaluate(manifest, split, predictor, out):
    rows = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError("Empty evaluation split")
    out.mkdir(parents=True, exist_ok=False)
    matrix = np.zeros((5, 5), dtype=np.int64)
    times = []
    with (out / "per-image.jsonl").open("w") as stream:
        for i, r in enumerate(selected):
            files = [manifest.parent / r[k] for k in ("image", "mask")]
            if any(
                not p.resolve().is_relative_to(manifest.parent.resolve())
                or sha(p) != r[k + "_sha256"]
                for p, k in zip(files, ("image", "mask"))
            ):
                raise ValueError("Dataset identity mismatch")
            with Image.open(files[0]) as image:
                start = time.perf_counter()
                pred = predictor.predict(image)
                times.append(time.perf_counter() - start)
            target = read_mask(files[1])
            m = counts(target, pred)
            matrix += m
            stream.write(
                json.dumps(
                    dict(
                        group=r["group"],
                        image=r["image"],
                        metrics=report(m),
                        structures=structures(target, pred),
                        seconds=times[-1],
                    )
                )
                + "\n"
            )
            if i < 12 and np.any(target != pred):
                render_labels(pred)[1].save(out / f"prediction-{i}.png")
    result = dict(
        schema=1,
        split=split,
        manifest_sha256=sha(manifest),
        model=predictor.identity,
        grid="oriented_source_pixels",
        image_count=len(selected),
        plans=len({r["group"] for r in selected}),
        metrics=report(matrix),
        latency_p50_p95_seconds=np.percentile(times, [50, 95]).tolist(),
        peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        object_iou=0.5,
        boundary_tolerance_source_px=2,
    )
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=["val", "test", "holdout"], default="val")
    args = parser.parse_args()
    evaluate(args.manifest, args.split, Predictor.env(), args.out)
