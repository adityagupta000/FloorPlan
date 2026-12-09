"""Convert supported SVG polygons to source-raster coordinates; reject ambiguous mappings."""

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[Ee][-+]?\d+)?"


def numbers(text):
    if re.sub(NUMBER, "", text).strip(" ,\t\n\r"):
        raise ValueError("Unsupported coordinate syntax")
    return [float(x) for x in re.findall(NUMBER, text)]


def transform(value):
    result = np.eye(3)
    for op, args in re.findall(r"(\w+)\s*\(([^)]*)\)", value):
        v = numbers(args)
        m = np.eye(3)
        if op == "matrix" and len(v) == 6:
            a, b, c, d, e, f = v
            m = np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        elif op == "translate" and len(v) in (1, 2):
            m[:2, 2] = [v[0], v[1] if len(v) == 2 else 0]
        elif op == "scale" and len(v) in (1, 2):
            m[0, 0], m[1, 1] = v[0], v[-1]
        elif op == "rotate" and len(v) in (1, 3):
            a = np.deg2rad(v[0])
            m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
            if len(v) == 3:
                m[:2, 2] = v[1:] - m[:2, :2] @ v[1:]
        else:
            raise ValueError("Unsupported SVG transform")
        result = result @ m
    if re.sub(r"\w+\s*\([^)]*\)", "", value).strip(" ,"):
        raise ValueError("Malformed transform")
    return result


def parse_svg_with_group_classes(svg_path, classes_to_extract, size=None):
    root = ET.parse(svg_path).getroot()
    view = numbers(root.get("viewBox", ""))
    matrix = np.eye(3)
    if size:
        if not view:
            if not all(root.get(k) for k in ("width", "height")):
                raise ValueError("Missing SVG coordinate frame")
            view = [
                0,
                0,
                *[float(root.get(k).removesuffix("px")) for k in ("width", "height")],
            ]
        x, y, w, h = view
        if min(w, h) <= 0:
            raise ValueError("Invalid viewBox")
        sx, sy = size[0] / w, size[1] / h
        if root.get(
            "preserveAspectRatio", "xMidYMid meet"
        ) != "none" and not np.isclose(sx, sy, rtol=0.002):
            raise ValueError("Confirm SVG/raster aspect mapping")
        matrix = np.array([[sx, 0, -x * sx], [0, sy, -y * sy], [0, 0, 1]])
    lookup = {k.lower(): k.title() for k in classes_to_extract}
    items = []

    def visit(node, label, frame):
        tag = node.tag.split("}")[-1]
        if tag in ("defs", "metadata", "title", "desc"):
            return
        for token in node.get("class", "").lower().split():
            if token.startswith("space"):
                label = "Floor"
                break
            if token in lookup:
                label = lookup[token]
                break
        frame = frame @ transform(node.get("transform", ""))
        if tag == "polygon" and label:
            coords = np.array(numbers(node.get("points", ""))).reshape(-1, 2)
            coords = coords @ frame[:2, :2].T + frame[:2, 2]
            if len(set(map(tuple, coords))) < 3 or not np.isfinite(coords).all():
                raise ValueError("Invalid polygon")
            if (
                abs(
                    np.dot(coords[:, 0], np.roll(coords[:, 1], 1))
                    - np.dot(coords[:, 1], np.roll(coords[:, 0], 1))
                )
                < 1e-8
            ):
                raise ValueError("Degenerate polygon")
            if size and ((coords < 0).any() or (coords > size).any()):
                raise ValueError("Polygon outside reference image")
            items.append(dict(name=label, points=coords.tolist()))
        elif label and tag in (
            "path",
            "rect",
            "line",
            "polyline",
            "use",
            "ellipse",
            "circle",
        ):
            raise ValueError("Unsupported labeled SVG shape: " + tag)
        for child in node:
            visit(child, label, frame)

    visit(root, None, matrix)
    if not items:
        raise ValueError("No supported annotations")
    return items


def create_annotation_xml(polygons, output_path):
    root = ET.Element("annotation")
    for p in polygons:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = p["name"]
        points = ET.SubElement(obj, "points")
        for x, y in p["points"]:
            pt = ET.SubElement(points, "point")
            ET.SubElement(pt, "x").text = f"{x:.6f}"
            ET.SubElement(pt, "y").text = f"{y:.6f}"
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("svg", type=Path)
    parser.add_argument("xml", type=Path)
    parser.add_argument("--size", nargs=2, type=int, required=True)
    args = parser.parse_args()
    if args.xml.exists():
        raise FileExistsError(args.xml)
    create_annotation_xml(
        parse_svg_with_group_classes(args.svg, ["Wall", "Door", "Window"], args.size),
        args.xml,
    )
