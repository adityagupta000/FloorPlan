"""Cell-edge vectorization preserves thin features, courtyard holes and disjoint floors."""

import argparse
import hashlib
from pathlib import Path
import re
import numpy as np
import trimesh
from shapely import (
    box,
    coverage_is_valid,
    coverage_simplify,
    hausdorff_distance,
    remove_repeated_points,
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
FIT_TILE_SIZE_PX = 64
FIT_WIDTH_AGREEMENT_PX = 0.1  # The analytic diagonal raster differs by 0.058 px.
DEFAULT_WALL_HEIGHT_M = 2.50
DEFAULT_DOOR_HEAD_HEIGHT_M = 2.05
DEFAULT_WINDOW_SILL_HEIGHT_M = 0.85
DEFAULT_WINDOW_HEAD_HEIGHT_M = 2.05
WINDOW_RAIL_HEIGHT_M = 0.035
COLORS = {
    "wall": [112, 117, 120, 255],
    "window": [60, 143, 172, 255],
    "floor": [220, 198, 158, 255],
}
WALL, SILL, TOP = (
    DEFAULT_WALL_HEIGHT_M,
    DEFAULT_WINDOW_SILL_HEIGHT_M,
    DEFAULT_WINDOW_HEAD_HEIGHT_M,
)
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


def _shared_length(left, right):
    left_boundary, right_boundary = left.boundary, right.boundary
    if left_boundary is None or right_boundary is None:
        return 0.0
    return left_boundary.intersection(right_boundary).length


def _oblique_angle(shape):
    if len(polygons(shape)) != 1:
        return None
    corners = np.asarray(shape.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    direction = sides[np.argmax(lengths)] / lengths.max()
    angle = abs(np.degrees(np.arctan2(direction[1], direction[0]))) % 180
    return min(angle, 180 - angle)


def _fit_oblique_wall(shape, tile):
    parts = polygons(shape)
    if len(parts) != 1 or parts[0].interiors:
        return None
    part = parts[0]
    if part.boundary.intersection(tile.boundary).length > 1e-8:
        return None

    corners = np.asarray(shape.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    direction = sides[np.argmax(lengths)] / lengths.max()
    angle = _oblique_angle(shape)
    # At 45 degrees both raster edge directions provide equally plausible faces.
    if 44 <= angle <= 46:
        return None

    points = np.asarray(part.exterior.coords[:-1])
    ends = np.roll(points, -1, axis=0)
    edges = ends - points
    edge_lengths = np.linalg.norm(edges, axis=1)
    midpoints = (points + ends) / 2
    along = np.abs((edges / edge_lengths[:, None]) @ direction)
    selected = np.flatnonzero(along > 0.7)
    if len(selected) < 8:
        return None

    normal = np.array([-direction[1], direction[0]])
    projections = midpoints[selected] @ normal
    ordered = selected[np.argsort(projections)]
    best = None
    for split in range(3, len(ordered) - 2):
        lower, upper = ordered[:split], ordered[split:]
        lower_values = midpoints[lower] @ normal
        upper_values = midpoints[upper] @ normal
        lower_weights, upper_weights = edge_lengths[lower], edge_lengths[upper]
        lower_mean = np.average(lower_values, weights=lower_weights)
        upper_mean = np.average(upper_values, weights=upper_weights)
        error = np.sum(lower_weights * (lower_values - lower_mean) ** 2)
        error += np.sum(upper_weights * (upper_values - upper_mean) ** 2)
        if best is None or error < best[0]:
            best = error, lower, upper
    if best is None:
        return None

    directions = []
    for group in best[1:]:
        group_points = midpoints[group]
        weights = edge_lengths[group]
        center = np.average(group_points, axis=0, weights=weights)
        offsets = group_points - center
        covariance = np.einsum("i,ij,ik->jk", weights, offsets, offsets)
        _, vectors = np.linalg.eigh(covariance)
        fitted_direction = vectors[:, -1]
        if np.dot(fitted_direction, direction) < 0:
            fitted_direction = -fitted_direction
        directions.append(fitted_direction)
    if np.degrees(
        np.arccos(np.clip(np.dot(directions[0], directions[1]), -1, 1))
    ) > 2:
        return None
    direction = directions[0] + directions[1]
    direction /= np.linalg.norm(direction)
    normal = np.array([-direction[1], direction[0]])
    offsets = [
        np.average(midpoints[group] @ normal, weights=edge_lengths[group])
        for group in best[1:]
    ]
    low, high = sorted(offsets)
    if high - low <= 1:
        return None
    along_coordinates = points @ direction
    start, end = along_coordinates.min(), along_coordinates.max()
    if abs((high - low) - part.area / (end - start)) > FIT_WIDTH_AGREEMENT_PX:
        return None
    # Keep a numerical margin so the fitted boundary remains strictly in-bounds.
    safety_margin = min(1e-6, (high - low - 1) / 2)
    low += safety_margin
    high -= safety_margin

    fitted = Polygon(
        [
            start * direction + low * normal,
            end * direction + low * normal,
            end * direction + high * normal,
            start * direction + high * normal,
        ]
    )
    if (
        not fitted.is_valid
        or part.hausdorff_distance(fitted) > FIT_MAX_DISPLACEMENT_PX + 1e-8
        or sum(edge_lengths[selected]) < 0.6 * (end - start)
    ):
        return None
    return fitted


def _tile_partition(labels, shapes, bounds):
    x0, y0, x1, y1 = bounds
    tile = box(x0 - 0.5, y0 - 0.5, x1 - 0.5, y1 - 0.5)
    original = {
        cls: shapes[cls].intersection(tile)
        for cls in range(1, 5)
    }
    original[0] = tile.difference(unary_union(list(original.values())))

    linework = [tile.boundary]
    linework.extend(
        shape.boundary for shape in original.values() if not shape.is_empty
    )
    regions = list(polygonize(unary_union(linework)))
    if len(regions) > MAX_RUNS or not regions or not coverage_is_valid(regions):
        return original, "invalid_source_coverage"

    height, width = labels.shape
    classes = []
    for region in regions:
        point = region.representative_point()
        x = min(width - 1, max(0, int(np.floor(point.x + 0.5))))
        y = min(height - 1, max(0, int(np.floor(point.y + 0.5))))
        classes.append(int(labels[y, x]))

    fitted_regions = coverage_simplify(regions, FIT_TOLERANCE_PX)
    if (
        not coverage_is_valid(fitted_regions)
        or abs(unary_union(fitted_regions).symmetric_difference(tile).area) > 1e-8
    ):
        return original, "invalid_candidate_coverage"

    fitted = {
        cls: (
            unary_union(
                [
                    region
                    for region, label in zip(fitted_regions, classes)
                    if label == cls
                ]
            )
            if cls in classes
            else Polygon()
        )
        for cls in range(5)
    }
    if (
        all(original[cls].is_empty for cls in range(2, 5))
        and not original[1].is_empty
    ):
        angle = _oblique_angle(original[1])
        if angle is not None and (0 < angle < 44 or 46 < angle < 90):
            joint_wall = _fit_oblique_wall(original[1], tile)
            if joint_wall is None:
                return original, "ambiguous_wall_fit"
            fitted[1] = joint_wall
            fitted[0] = tile.difference(joint_wall)

    for cls in range(5):
        before, after = original[cls], fitted[cls]
        if (
            not after.is_valid
            or (
                before.is_empty != after.is_empty
                or (
                    not before.is_empty
                    and hausdorff_distance(
                        before, after, densify=0.25
                    )
                    > FIT_MAX_DISPLACEMENT_PX + 1e-8
                )
            )
            or len(polygons(before)) != len(polygons(after))
            or sum(len(part.interiors) for part in polygons(before))
            != sum(len(part.interiors) for part in polygons(after))
        ):
            return original, "geometry_or_displacement"

    for left in range(5):
        for right in range(left + 1, 5):
            if (
                (_shared_length(original[left], original[right]) > 1e-8)
                != (_shared_length(fitted[left], fitted[right]) > 1e-8)
            ):
                return original, "adjacency_change"

    for cls in range(5):
        if original[cls].is_empty:
            continue
        before_boundary, after_boundary = (
            original[cls].boundary,
            fitted[cls].boundary,
        )
        before_border = before_boundary.intersection(tile.boundary)
        after_border = after_boundary.intersection(tile.boundary)
        if before_border.symmetric_difference(after_border).length > 1e-8:
            return original, "tile_border_change"

    return fitted, None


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

    original = {
        0: domain.difference(unary_union([shapes[cls] for cls in range(1, 5)])),
        **shapes,
    }
    tile_parts = {cls: [] for cls in range(5)}
    for y0 in range(0, height, FIT_TILE_SIZE_PX):
        for x0 in range(0, width, FIT_TILE_SIZE_PX):
            fitted_tile, _ = _tile_partition(
                labels,
                shapes,
                (
                    x0,
                    y0,
                    min(width, x0 + FIT_TILE_SIZE_PX),
                    min(height, y0 + FIT_TILE_SIZE_PX),
                ),
            )
            for cls in range(5):
                tile_parts[cls].append(fitted_tile[cls])
    fitted = {cls: unary_union(parts) for cls, parts in tile_parts.items()}

    fitted_linework = [domain.boundary]
    fitted_linework.extend(
        fitted[cls].boundary
        for cls in range(1, 5)
        if not fitted[cls].is_empty
    )
    fitted_regions = list(polygonize(unary_union(fitted_linework)))
    if (
        len(fitted_regions) > MAX_RUNS
        or not fitted_regions
        or not coverage_is_valid(fitted_regions)
        or abs(unary_union(fitted_regions).symmetric_difference(domain).area)
        > 1e-8
    ):
        return shapes

    for cls in range(5):
        before, after = original[cls], fitted[cls]
        if (
            not after.is_valid
            or (
                before.is_empty != after.is_empty
                or (
                    not before.is_empty
                    and hausdorff_distance(
                        before, after, densify=0.25
                    )
                    > FIT_MAX_DISPLACEMENT_PX + 1e-8
                )
            )
            or len(polygons(before)) != len(polygons(after))
            or sum(len(part.interiors) for part in polygons(before))
            != sum(len(part.interiors) for part in polygons(after))
        ):
            return shapes

    for left in range(5):
        for right in range(left + 1, 5):
            before_touch = _shared_length(original[left], original[right]) > 1e-8
            after_touch = _shared_length(fitted[left], fitted[right]) > 1e-8
            if before_touch != after_touch:
                return shapes
    return {
        cls: fitted[cls].simplify(0, preserve_topology=True)
        for cls in range(1, 5)
    }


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


def _opening_wall_face_geometry(opening, walls):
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
    return fitted, axis, u1 - u0


def opening_to_wall_faces(opening, walls):
    return _opening_wall_face_geometry(opening, walls)[0]


def _hosted_openings(shapes, mask_revision):
    hosted = []
    for cls in (2, 3):
        kind = "door" if cls == 2 else "window"
        parts = sorted(
            polygons(shapes[cls]),
            key=lambda part: (
                part.centroid.y,
                part.centroid.x,
                part.wkb,
            ),
        )
        for opening in parts:
            if not host_ends(opening, shapes[1]):
                continue
            faces, axis, width_px = _opening_wall_face_geometry(opening, shapes[1])
            normal = np.asarray([-axis[1], axis[0]], dtype=float)
            depth_px = float(
                np.ptp(np.asarray(faces.exterior.coords, dtype=float) @ normal)
            )
            identity = hashlib.sha256(
                kind.encode() + b":" + opening.wkb
            ).hexdigest()[:20]
            center = np.asarray(opening.centroid.coords[0], dtype=float)
            hosted.append(
                dict(
                    opening_id=f"r{mask_revision}-{kind}-{identity}",
                    kind=kind,
                    class_id=cls,
                    width_px=float(width_px),
                    depth_px=depth_px,
                    axis=axis,
                    center=[float(center[0]), float(center[1])],
                    opening=opening,
                    wall_faces=faces,
                )
            )
    return hosted


def _ring_coordinates(ring):
    return [[float(x), float(y)] for x, y in ring.coords]


def fitted_outline_from_shapes(shapes):
    """Bounded source-pixel outline payload for review and inspection."""
    boundaries = []
    for cls in range(1, 5):
        polygons_payload = []
        for part in polygons(shapes[cls]):
            if not part.is_valid or part.is_empty:
                continue
            polygons_payload.append(
                dict(
                    exterior=_ring_coordinates(part.exterior),
                    interiors=[
                        _ring_coordinates(interior) for interior in part.interiors
                    ],
                )
            )
            if sum(len(payload["exterior"]) for payload in polygons_payload) > MAX_RUNS:
                raise Problem("geometry_limit", 422)
        if polygons_payload:
            boundaries.append(dict(class_id=cls, polygons=polygons_payload))
    return boundaries


def detached_openings_from_shapes(shapes, mask_revision):
    detached = []
    for cls in (2, 3):
        kind = "door" if cls == 2 else "window"
        for opening in polygons(shapes[cls]):
            if host_ends(opening, shapes[1]):
                continue
            center = np.asarray(opening.centroid.coords[0], dtype=float)
            min_x, min_y, max_x, max_y = opening.bounds
            identity = hashlib.sha256(
                kind.encode() + b":" + opening.wkb
            ).hexdigest()[:20]
            detached.append(
                dict(
                    opening_id=f"r{mask_revision}-{kind}-{identity}",
                    kind=kind,
                    center=[float(center[0]), float(center[1])],
                    bounds=[
                        float(min_x),
                        float(min_y),
                        float(max_x),
                        float(max_y),
                    ],
                )
            )
    return detached


def hosted_openings(labels, mask_revision):
    """Return revision-scoped identifiers and fitted widths for attached openings."""
    shapes = fit_boundaries(labels, footprints(labels))
    return hosted_openings_from_shapes(shapes, mask_revision)


def hosted_openings_from_shapes(shapes, mask_revision):
    return [
        {
            "opening_id": opening["opening_id"],
            "kind": opening["kind"],
            "width_px": opening["width_px"],
            "depth_px": opening["depth_px"],
            "axis": [
                float(opening["axis"][0]),
                float(opening["axis"][1]),
            ],
            "center": opening["center"],
        }
        for opening in _hosted_openings(shapes, mask_revision)
    ]


_DIMENSION_KEYS = {
    "wall_height",
    "door_head_height",
    "window_sill_height",
    "window_head_height",
}
_OPENING_DIMENSION_KEYS = {
    "door": {"door_head_height"},
    "window": {"window_sill_height", "window_head_height"},
}
_VERTICAL_UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "ft": 0.3048}


def _dimension_number(value, minimum):
    if type(value) not in (int, float) or not np.isfinite(value):
        raise Problem("invalid_vertical_dimension", 422)
    value = float(value)
    if not minimum <= value <= 10.0:
        raise Problem("vertical_dimension_out_of_range", 422)
    return value


def resolve_vertical_dimensions(dimensions, overrides, openings):
    if not isinstance(dimensions, dict) or set(dimensions) - _DIMENSION_KEYS:
        raise Problem("invalid_vertical_dimensions", 422)
    if not isinstance(overrides, dict):
        raise Problem("invalid_opening_overrides", 422)
    normalized = {
        key: _dimension_number(
            value,
            0.1 if key == "wall_height" or key.endswith("head_height") else 0.0,
        )
        for key, value in dimensions.items()
    }
    wall_height = normalized.get("wall_height", DEFAULT_WALL_HEIGHT_M)
    door_head = normalized.get(
        "door_head_height", DEFAULT_DOOR_HEAD_HEIGHT_M
    )
    window_sill = normalized.get(
        "window_sill_height", DEFAULT_WINDOW_SILL_HEIGHT_M
    )
    window_head = normalized.get(
        "window_head_height", DEFAULT_WINDOW_HEAD_HEIGHT_M
    )
    if door_head > wall_height or window_head > wall_height:
        raise Problem("opening_head_exceeds_wall", 422)
    if (
        window_sill >= window_head
        or window_head - window_sill < 2 * WINDOW_RAIL_HEIGHT_M
    ):
        raise Problem("invalid_window_vertical_clearance", 422)

    opening_by_id = {opening["opening_id"]: opening for opening in openings}
    if set(overrides) - opening_by_id.keys():
        raise Problem("unknown_opening_override", 422)
    resolved_overrides = {}
    for opening_id, values in overrides.items():
        opening = opening_by_id[opening_id]
        allowed = _OPENING_DIMENSION_KEYS[opening["kind"]]
        if (
            not isinstance(values, dict)
            or not values
            or set(values) - allowed
        ):
            raise Problem("invalid_opening_override", 422)
        override = {
            key: _dimension_number(
                value,
                0.1 if key.endswith("head_height") else 0.0,
            )
            for key, value in values.items()
        }
        door_value = override.get("door_head_height", door_head)
        sill_value = override.get("window_sill_height", window_sill)
        head_value = override.get("window_head_height", window_head)
        if door_value > wall_height or head_value > wall_height:
            raise Problem("opening_head_exceeds_wall", 422)
        if (
            sill_value >= head_value
            or head_value - sill_value < 2 * WINDOW_RAIL_HEIGHT_M
        ):
            raise Problem("invalid_window_vertical_clearance", 422)
        resolved_overrides[opening_id] = override
    return dict(
        wall_height=wall_height,
        door_head_height=door_head,
        window_sill_height=window_sill,
        window_head_height=window_head,
        opening_overrides=resolved_overrides,
    )


def normalize_vertical_inputs(unit, dimensions, overrides, openings, mask_revision):
    if not isinstance(unit, str) or unit not in _VERTICAL_UNITS:
        raise Problem("invalid_vertical_unit", 422)
    if not isinstance(dimensions, dict) or set(dimensions) - _DIMENSION_KEYS:
        raise Problem("invalid_vertical_dimensions", 422)
    if not isinstance(overrides, list) or len(overrides) > len(openings):
        raise Problem("invalid_opening_overrides", 422)
    factor = _VERTICAL_UNITS[unit]

    def convert(values, allowed):
        if not isinstance(values, dict) or set(values) - allowed:
            raise Problem("invalid_vertical_dimensions", 422)
        result = {}
        for key, value in values.items():
            if type(value) not in (int, float) or not np.isfinite(value):
                raise Problem("invalid_vertical_dimension", 422)
            result[key] = float(value) * factor
        return result

    normalized_dimensions = convert(dimensions, _DIMENSION_KEYS)
    opening_by_id = {opening["opening_id"]: opening for opening in openings}
    normalized_overrides = {}
    for entry in overrides:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"opening_id", "dimensions"}
            or not isinstance(entry["opening_id"], str)
        ):
            raise Problem("invalid_opening_override", 422)
        opening_id = entry["opening_id"]
        if opening_id in normalized_overrides:
            raise Problem("duplicate_opening_override", 422)
        if opening_id not in opening_by_id:
            match = re.match(r"^r([0-9]+)-", opening_id)
            if match and int(match.group(1)) != mask_revision:
                raise Problem("stale_opening_override", 409)
            raise Problem("unknown_opening_override", 422)
        kind = opening_by_id[opening_id]["kind"]
        values = convert(entry["dimensions"], _OPENING_DIMENSION_KEYS[kind])
        normalized_overrides[opening_id] = values

    resolve_vertical_dimensions(
        normalized_dimensions, normalized_overrides, openings
    )
    return normalized_dimensions, normalized_overrides


def build_scene(labels, scale, dimensions=None, opening_overrides=None, mask_revision=1):
    shapes = fit_boundaries(labels, footprints(labels))
    return build_scene_from_shapes(
        shapes, scale, dimensions, opening_overrides, mask_revision
    )


def build_scene_from_shapes(
    shapes, scale, dimensions=None, opening_overrides=None, mask_revision=1
):
    scene, warnings = trimesh.Scene(), set()
    faces = 0
    openings = _hosted_openings(shapes, mask_revision)
    dimensions = resolve_vertical_dimensions(
        dimensions or {}, opening_overrides or {}, openings
    )

    def add(shape, base, top, role):
        nonlocal faces
        if top < base:
            raise Problem("invalid_vertical_dimension", 422)
        if top == base:
            return
        for part in polygons(shape):
            if len(scene.geometry) >= MAX_PARTS or len(part.exterior.coords) > MAX_RUNS:
                raise Problem("geometry_limit", 422)
            part = part.simplify(0, preserve_topology=True)
            part = remove_repeated_points(part, tolerance=1e-12)
            if not part.is_valid:
                raise Problem("invalid_geometry", 422)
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

    opening_count = 0
    for cls in (2, 3):
        opening_count += len(polygons(shapes[cls]))
        if opening_count > MAX_PARTS:
            raise Problem("geometry_limit", 422)
    if len(openings) < opening_count:
        warnings.add("unattached_opening")
    fitted_openings = [opening["wall_faces"] for opening in openings]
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
    add(wall_shape, 0, dimensions["wall_height"], "wall")
    if shapes[4].is_empty:
        warnings.add("floor_missing")
    for opening in openings:
        per_opening = dimensions["opening_overrides"].get(
            opening["opening_id"], {}
        )
        wall_faces = opening["wall_faces"]
        if opening["kind"] == "door":
            head = per_opening.get(
                "door_head_height", dimensions["door_head_height"]
            )
            add(wall_faces, head, dimensions["wall_height"], "wall")
        else:
            sill = per_opening.get(
                "window_sill_height", dimensions["window_sill_height"]
            )
            head = per_opening.get(
                "window_head_height", dimensions["window_head_height"]
            )
            add(wall_faces, 0, sill, "wall")
            add(
                wall_faces,
                sill,
                sill + WINDOW_RAIL_HEIGHT_M,
                "window",
            )
            add(
                wall_faces,
                head - WINDOW_RAIL_HEIGHT_M,
                head,
                "window",
            )
            add(wall_faces, head, dimensions["wall_height"], "wall")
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
