"""Cell-edge vectorization preserves thin features, courtyard holes and disjoint floors."""

import argparse
from pathlib import Path
import numpy as np
import trimesh
from shapely import box, unary_union
from shapely.geometry import Polygon
from .images import Problem, read_mask, validate_labels

MAX_RUNS = 45_000
MAX_PARTS = 4_000
MAX_FACES = 500_000
COLORS = {
    "wall": [112, 117, 120, 255],
    "window": [60, 143, 172, 255],
    "floor": [220, 198, 158, 255],
}
WALL, SILL, TOP = 2.5, 0.85, 2.05


def footprints(labels):
    """Merge matching spans vertically before unioning. Edges lie between pixel centers."""
    validate_labels(labels)
    if labels.size > 8_000_000:
        raise Problem("geometry_limit", 422)
    rectangles = {i: [] for i in range(1, 5)}
    active = {}
    count = 0
    for y, row in enumerate(labels):
        edges = np.r_[0, np.flatnonzero(row[1:] != row[:-1]) + 1, row.size]
        spans = {
            (int(row[a]), int(a), int(b))
            for a, b in zip(edges[:-1], edges[1:])
            if row[a]
        }
        for span in active.keys() - spans:
            cls, a, b = span
            rectangles[cls].append(
                box(a - 0.5, active.pop(span) - 0.5, b - 0.5, y - 0.5)
            )
        for span in spans - active.keys():
            active[span] = y
            count += 1
        if count > MAX_RUNS:
            raise Problem("geometry_limit", 422)
    for (cls, a, b), start in active.items():
        rectangles[cls].append(box(a - 0.5, start - 0.5, b - 0.5, len(labels) - 0.5))
    return {cls: unary_union(parts) for cls, parts in rectangles.items()}


def polygons(shape):
    if shape.is_empty:
        return []
    if isinstance(shape, Polygon):
        return [shape]
    return (
        [p for child in shape.geoms for p in polygons(child)]
        if hasattr(shape, "geoms")
        else []
    )


def host_ends(opening, walls):
    """Check both long-axis end faces for positive-length direct wall contact."""
    coords = np.asarray(opening.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(coords, -1, axis=0) - coords
    axis = sides[np.argmax(np.linalg.norm(sides, axis=1))]
    axis = axis / np.linalg.norm(axis)
    center = np.asarray(opening.centroid.coords[0])
    along = (coords - center) @ axis
    contact = opening.boundary.intersection(walls.boundary)
    if contact.is_empty or contact.length <= 0:
        return False
    from shapely.ops import transform

    projected = transform(
        lambda x, y, z=None: (
            (np.asarray(x) - center[0]) * axis[0]
            + (np.asarray(y) - center[1]) * axis[1],
            -(np.asarray(x) - center[0]) * axis[1]
            + (np.asarray(y) - center[1]) * axis[0],
        ),
        contact,
    )
    lo, hi = along.min(), along.max()
    tol = min(0.75, (hi - lo) * 0.15)
    return all(
        projected.intersection(box(a, -1e7, b, 1e7)).length > 0
        for a, b in ((lo - 0.01, lo + tol), (hi - tol, hi + 0.01))
    )


def build_scene(labels, scale):
    shapes = footprints(labels)
    scene, warnings = trimesh.Scene(), set()
    faces = 0

    def add(shape, base, top, role):
        nonlocal faces
        for part in polygons(shape):
            if len(scene.geometry) >= MAX_PARTS or len(part.exterior.coords) > MAX_RUNS:
                raise Problem("geometry_limit", 422)
            mesh = trimesh.creation.extrude_polygon(
                part, height=top - base, engine="earcut"
            )
            mesh.apply_scale([scale, scale, 1])
            mesh.apply_translation([0, 0, base])
            mesh.apply_transform(
                np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
            )
            faces += len(mesh.faces)
            if (
                faces > MAX_FACES
                or not np.isfinite(mesh.vertices).all()
                or not mesh.nondegenerate_faces().all()
            ):
                raise Problem("invalid_or_oversized_mesh", 422)
            mesh.visual.vertex_colors = COLORS[role]
            name = f"{role}_{len(scene.geometry)}"
            scene.add_geometry(mesh, node_name=name, geom_name=name)

    add(shapes[4], -0.03, 0, "floor")
    add(shapes[1], 0, WALL, "wall")
    if shapes[4].is_empty:
        warnings.add("floor_missing")
    for cls in (2, 3):
        openings = polygons(shapes[cls])
        if len(openings) > MAX_PARTS:
            raise Problem("geometry_limit", 422)
        for opening in openings:
            if not host_ends(opening, shapes[1]):
                warnings.add("unattached_opening")
                continue
            add(opening, TOP, WALL, "wall")
            if cls == 3:
                add(opening, 0, SILL, "wall")
                add(opening, SILL, SILL + 0.035, "window")
                add(opening, TOP - 0.035, TOP, "window")
    if not scene.geometry:
        raise Problem("insufficient_geometry", 422)
    return scene, sorted(warnings)


def export_scene(scene, fmt):
    import io

    if fmt == "glb":
        data = scene.export(file_type="glb")
    elif fmt == "obj":
        data = scene.to_geometry().export(file_type="obj", include_color=True).encode()
    else:
        raise ValueError("Unsupported mesh format")
    if len(data) > 64 * 1024 * 1024:
        raise Problem("mesh_limit", 422)
    check = trimesh.load(io.BytesIO(data), file_type=fmt, force="scene", process=False)
    if (
        not check.geometry
        or not np.isfinite(check.bounds).all()
        or not np.allclose(check.bounds, scene.bounds, atol=1e-5)
    ):
        raise Problem("invalid_mesh", 422)
    return data


def generate_obj_from_mask(mask_path, output_obj_path, verbose=True):
    labels = read_mask(mask_path)
    scene, _ = build_scene(labels, 5.12 / max(labels.shape))
    Path(output_obj_path).write_bytes(export_scene(scene, "obj"))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mask")
    parser.add_argument("out")
    args = parser.parse_args()
    generate_obj_from_mask(args.mask, args.out)
