"""Run all four validation candidates. Never selects release targets automatically."""

import argparse
import gc
import json
from pathlib import Path
from backend.inference import Predictor
from .confusion import evaluate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("sha256")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = []
    for policy in ("stretch", "fit"):
        for k in (1, 4):
            model = Predictor.load(args.checkpoint, args.sha256, "cpu", policy, k)
            result = evaluate(args.manifest, "val", model, args.out / f"{policy}-{k}")
            summary.append(
                {
                    key: result[key]
                    for key in ("model", "metrics", "latency_p50_p95_seconds")
                }
            )
            del model
            gc.collect()
    (args.out / "comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
