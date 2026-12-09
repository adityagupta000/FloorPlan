"""Build an immutable, group-split dataset. Source files are read-only."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from backend.images import NAMES
from .svg_to_xml import parse_svg_with_group_classes, create_annotation_xml
from .confusion import sha


def polygons_to_mask(polygons, size):
    layers = [np.zeros(size[::-1], dtype=np.uint8) for _ in NAMES]
    for poly in polygons:
        cls = NAMES.index(poly["name"].lower())
        pts = np.asarray(poly["points"], dtype=np.int32)
        if cls == 1:
            cv2.polylines(layers[cls], [pts], True, 1, 4)
        cv2.fillPoly(layers[cls], [pts], cls)
    mask = layers[0]
    for cls in (4, 1, 2, 3):
        np.copyto(mask, layers[cls], where=layers[cls] > 0)
    removed = {}
    for cls in (2, 3):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask == cls).astype("uint8")
        )
        tiny = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < 25) + 1
        drop = np.isin(labels, tiny)
        removed[NAMES[cls]] = dict(components=len(tiny), pixels=int(drop.sum()))
        mask[drop] = 0
    return mask, removed


def build(root, splits, out, aligned_variants=False):
    root = root.resolve()
    out = out.resolve()
    if out.exists() or out.is_relative_to(root):
        raise ValueError("Use a new output outside the dataset")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=out.parent))
    seen_groups = set()
    seen_hash = {}
    fingerprints = []
    rows = []
    near = []
    try:
        for split, listing in splits.items():
            groups = [
                s.strip().replace(chr(92), "/").lstrip("/")
                for s in listing.read_text().splitlines()
                if s.strip()
            ]
            if not groups:
                raise ValueError("Empty split: " + split)
            for group in groups:
                folder = (root / group).resolve()
                if not folder.is_relative_to(root) or folder in seen_groups:
                    raise ValueError("Duplicate or invalid group " + group)
                seen_groups.add(folder)
                refs = sorted(folder.glob("*_scaled.png"))
                if len(refs) != 1:
                    raise ValueError("Expected one reference image for " + group)
                with Image.open(refs[0]) as ref:
                    size = ref.size
                svg = folder / "model.svg"
                polys = parse_svg_with_group_classes(
                    svg, ["Wall", "Door", "Window"], size
                )
                base, removed = polygons_to_mask(polys, size)
                variants = sorted(
                    p
                    for p in folder.iterdir()
                    if p.suffix.lower() in (".jpg", ".png", ".jpeg") and p != refs[0]
                )
                images = variants if aligned_variants and variants else refs
                for path in images:
                    with Image.open(path) as src:
                        if src.getexif().get(274, 1) != 1:
                            raise ValueError(
                                "Variant orientation requires registration"
                            )
                        img = src.convert("RGB")
                    if not np.isclose(
                        img.width / img.height, size[0] / size[1], rtol=0.002
                    ):
                        raise ValueError("Variant requires registration")
                    raw = hashlib.sha256(
                        str(img.size).encode() + img.tobytes()
                    ).hexdigest()
                    for kind, key in (("raster", raw), ("svg", sha(svg))):
                        previous = seen_hash.setdefault((kind, key), split)
                        if previous != split:
                            raise ValueError(
                                "Cross-split duplicate " + kind + " in " + group
                            )
                    small = np.array(
                        img.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
                    )
                    signatures = [
                        int.from_bytes(
                            np.packbits(np.rot90(small, k) > small.mean()).tobytes()
                        )
                        for k in range(4)
                    ]
                    for old_split, old_group, signature in fingerprints:
                        if (
                            old_split != split
                            and min((v ^ signature).bit_count() for v in signatures)
                            <= 8
                        ):
                            near.append([old_group, group])
                    fingerprints.append((split, group, signatures[0]))
                    image_path = Path("images") / split / group / (path.stem + ".png")
                    mask_path = (
                        Path("masks") / split / group / (path.stem + "_mask.png")
                    )
                    dst = temp / image_path
                    if dst.exists():
                        raise ValueError("Colliding output stem: " + path.stem)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    (temp / mask_path).parent.mkdir(parents=True, exist_ok=True)
                    img.save(dst)
                    mask = Image.fromarray(base).resize(
                        img.size, Image.Resampling.NEAREST
                    )
                    mask.save(temp / mask_path)
                    hist = np.bincount(np.asarray(mask).ravel(), minlength=5)
                    rows.append(
                        dict(
                            group=group,
                            split=split,
                            image=str(image_path),
                            mask=str(mask_path),
                            image_sha256=sha(dst),
                            mask_sha256=sha(temp / mask_path),
                            svg_sha256=sha(svg),
                            source_sha256=sha(path),
                            reference=refs[0].name,
                            reference_size=size,
                            size=img.size,
                            histogram=hist.tolist(),
                            removed_reference=removed,
                            policy="floor-wall4-door-window-min25-v1",
                            variants_excluded=[
                                v.name for v in variants if v not in images
                            ],
                        )
                    )
                xml = temp / "annotations" / group / "annotation.xml"
                xml.parent.mkdir(parents=True, exist_ok=True)
                create_annotation_xml(polys, xml)
        (temp / "manifest.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        )
        (temp / "audit.json").write_text(
            json.dumps(
                dict(
                    groups=len(seen_groups),
                    images=len(rows),
                    near_duplicate_candidates=near,
                    split_hashes={k: sha(v) for k, v in splits.items()},
                    histogram=np.sum([r["histogram"] for r in rows], axis=0).tolist(),
                ),
                indent=2,
            )
        )
        temp.rename(out)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "train", "val", "test", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--aligned-variants",
        action="store_true",
        help="Use only after validating same-frame registration for all variants",
    )
    args = parser.parse_args()
    build(
        args.root,
        {k: getattr(args, k) for k in ("train", "val", "test")},
        args.out,
        args.aligned_variants,
    )
