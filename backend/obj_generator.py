"""Cell-edge vectorization preserves thin features, courtyard holes and disjoint floors."""

import argparse
from pathlib import Path
import numpy as np
import trimesh
from shapely import (
    box,
    coverage_is_valid,
    coverage_simplify,
    hausdorff_distance,
    unary_union,
)
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize
from .images import Problem, read_mask, validate_labels

MAX_RUNS = 45_000
MAX_PARTS = 4_000
MAX_FACES = 500_000
FIT_TOLERANCE_PX = 1.0
FIT_MAX_DISPLACEMENT_PX = 1.0
COLORS = {
    "wall": [112, 117, 120, 255],
    "window": [60, 143, 172, 255],
    "floor": [220, 198, 158, 255],
}
WALL, SILL, TOP = 2.5, 0.85, 2.05
OPENING_CUT_OVERLAP_M = 0.00005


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


def fit_boundaries(labels, shapes=None):
    """Simplify shared mask edges by at most one source pixel, or keep them intact."""
    if shapes is None:
        shapes = footprints(labels)
    height, width = labels.shape
    domain = box(-0.5, -0.5, width - 0.5, height - 0.5)
    linework = [domain.boundary]
    linework.extend(
        shapes[cls].boundary for cls in range(1, 5) if not shapes[cls].is_empty
    )
    regions = list(polygonize(unary_union(linework)))
    if len(regions) > MAX_RUNS or not regions or not coverage_is_valid(regions):
        return shapes
    if abs(unary_union(regions).symmetric_difference(domain).area) > 1e-8:
        return shapes

    classes = []
    for region in regions:
        point = region.representative_point()
        x = min(width - 1, max(0, int(np.floor(point.x + 0.5))))
        y = min(height - 1, max(0, int(np.floor(point.y + 0.5))))
        classes.append(int(labels[y, x]))

    fitted_regions = coverage_simplify(regions, FIT_TOLERANCE_PX)
    if not coverage_is_valid(fitted_regions):
        return shapes
    fitted = {}
    for cls in range(5):
        parts = [
            region
            for region, label in zip(fitted_regions, classes)
            if label == cls
        ]
        fitted[cls] = unary_union(parts) if parts else Polygon()
    original = {
        0: domain.difference(unary_union([shapes[cls] for cls in range(1, 5)])),
        **shapes,
    }
    for cls in range(5):
        before, after = original[cls], fitted[cls]
        if (
            not after.is_valid
            or hausdorff_distance(
                before, after, densify=0.25
            ) > FIT_MAX_DISPLACEMENT_PX + 1e-8
            or len(polygons(before)) != len(polygons(after))
            or sum(len(part.interiors) for part in polygons(before))
            != sum(len(part.interiors) for part in polygons(after))
        ):
            return shapes

    def shared_length(left, right):
        if left.is_empty or right.is_empty:
            return 0.0
        return left.boundary.intersection(right.boundary).length

    for left in range(5):
        for right in range(left + 1, 5):
            before_touch = shared_length(original[left], original[right]) > 1e-8
            after_touch = shared_length(fitted[left], fitted[right]) > 1e-8
            if before_touch != after_touch:
                return shapes
    return {cls: fitted[cls] for cls in range(1, 5)}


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


def opening_to_wall_faces(opening, walls):
    """Extend an opening across its local host-wall thickness without changing its run."""
    coords = np.asarray(opening.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(coords, -1, axis=0) - coords
    opening_axis = sides[np.argmax(np.linalg.norm(sides, axis=1))]
    opening_axis = opening_axis / np.linalg.norm(opening_axis)
    opening_width = float(np.min(np.linalg.norm(sides, axis=1)))
    opening_coordinates = np.asarray(opening.exterior.coords)
    opening_center = np.asarray(opening.centroid.coords[0])
    opening_length = float(
        np.ptp((opening_coordinates - opening_center) @ opening_axis)
    )
    host_edges = []
    for wall in polygons(walls):
        coords = np.asarray(wall.exterior.coords)
        for start, end in zip(coords, np.roll(coords, -1, axis=0)):
            edge = end - start
            length = np.linalg.norm(edge)
            if length < opening_length * 1.5:
                continue
            direction = edge / length
            alignment = abs(float(np.dot(direction, opening_axis)))
            if alignment < np.cos(np.deg2rad(15)):
                continue
            distance = LineString([start, end]).distance(opening)
            if distance <= max(8.0, 2.0 * opening_width):
                host_edges.append((distance, -alignment, direction))
    axis = (
        min(host_edges, key=lambda edge: (edge[0], edge[1]))[2]
        if host_edges
        else opening_axis
    )

    def to_local(x, y, z=None):
        x, y = np.asarray(x), np.asarray(y)
        return (
            x * axis[0] + y * axis[1],
            -x * axis[1] + y * axis[0],
        )

    def from_local(u, v, z=None):
        u, v = np.asarray(u), np.asarray(v)
        return (
            u * axis[0] - v * axis[1],
            u * axis[1] + v * axis[0],
        )

    from shapely.ops import transform

    local_opening = transform(to_local, opening)
    local_walls = transform(to_local, walls)
    u0, v0, u1, v1 = local_opening.bounds
    wall_bounds = local_walls.bounds
    offsets = {min(0.5, (u1 - u0) * 0.05), min(2.0, (u1 - u0) * 0.2)}
    min_face_width = max(0.5, (v1 - v0) * 0.5)
    max_face_width = max(4.0 * (v1 - v0), (v1 - v0) + 32.0)

    def line_parts(shape):
        if shape.is_empty:
            return []
        if shape.geom_type in ("LineString", "LinearRing", "Point"):
            return [shape]
        return [part for child in shape.geoms for part in line_parts(child)]

    face_extents = []
    for endpoint, direction in ((u0, 1), (u1, -1)):
        candidates = []
        for offset in offsets:
            for u in (endpoint + direction * offset, endpoint - direction * offset):
                section = local_walls.intersection(
                    LineString([(u, wall_bounds[1] - 1), (u, wall_bounds[3] + 1)])
                )
                intervals = []
                for part in line_parts(section):
                    values = np.asarray(part.coords)[:, 1]
                    low, high = float(values.min()), float(values.max())
                    if high >= v0 - 1.0 and low <= v1 + 1.0:
                        intervals.append((low, high))
                if intervals:
                    low = min(start for start, _ in intervals)
                    high = max(end for _, end in intervals)
                    if min_face_width <= high - low <= max_face_width:
                        candidates.append((high - low, low, high))
        if not candidates:
            raise Problem("opening_host_faces_unresolved", 422)
        _, low, high = min(
            candidates,
            key=lambda extent: abs(extent[0] - (v1 - v0)),
        )
        face_extents.append((low, high))

    fitted_local = Polygon(
        [
            (u0, face_extents[0][0]),
            (u1, face_extents[1][0]),
            (u1, face_extents[1][1]),
            (u0, face_extents[0][1]),
        ]
    )
    fitted = transform(from_local, fitted_local)
    # Host eligibility was checked before expansion; the expanded thickness can
    # be wider than the opening run, making host_ends infer the wrong axis.
    if not fitted.is_valid or fitted.is_empty:
        raise Problem("opening_host_faces_unresolved", 422)
    return fitted


def build_scene(labels, scale):
    shapes = fit_boundaries(labels, footprints(labels))
    scene, warnings = trimesh.Scene(), set()
    faces = 0
    openings_by_class = {cls: [] for cls in (2, 3)}

    def add(shape, base, top, role):
        nonlocal faces
        for part in polygons(shape):
            if len(scene.geometry) >= MAX_PARTS or len(part.exterior.coords) > MAX_RUNS:
                raise Problem("geometry_limit", 422)
            part = part.simplify(0, preserve_topology=True)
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

    for cls in (2, 3):
        openings = polygons(shapes[cls])
        if len(openings) > MAX_PARTS:
            raise Problem("geometry_limit", 422)
        for opening in openings:
            if not host_ends(opening, shapes[1]):
                warnings.add("unattached_opening")
                continue
            openings_by_class[cls].append(
                opening_to_wall_faces(opening, shapes[1])
            )

    fitted_openings = [
        opening
        for openings in openings_by_class.values()
        for opening in openings
    ]
    wall_shape = (
        shapes[1].difference(
            unary_union(
                [
                    opening.buffer(OPENING_CUT_OVERLAP_M / scale)
                    for opening in fitted_openings
                ]
            )
        )
        if fitted_openings
        else shapes[1]
    )
    if (
        fitted_openings
        and sum(opening.area for opening in fitted_openings)
        - unary_union(fitted_openings).area
        > 1e-8
    ):
        raise Problem("overlapping_openings", 422)

    add(shapes[4], -0.03, 0, "floor")
    add(wall_shape, 0, WALL, "wall")
    if shapes[4].is_empty:
        warnings.add("floor_missing")
    for cls in (2, 3):
        for opening in openings_by_class[cls]:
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
