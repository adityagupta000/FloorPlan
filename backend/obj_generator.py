"""Cell-edge vectorization preserves thin features, courtyard holes and disjoint floors."""

import argparse
import hashlib
from pathlib import Path
import re
import logging
import numpy as np
import trimesh
from shapely import (
    box,
    coverage_is_valid,
    coverage_simplify,
    constrained_delaunay_triangles,
    hausdorff_distance,
    remove_repeated_points,
    set_precision,
    unary_union,
)
from shapely.geometry import LineString, Polygon
from shapely.affinity import translate
from shapely.ops import polygonize, transform as transform_geometry
from .images import Problem, read_mask, validate_labels
from .regularize import PlanShapes, regularize_labels, smooth_complex_plan
from .measurements import (
    DEFAULT_VERTICAL_DIMENSIONS,
    ESTIMATED_LONGEST_SIDE_M,
    FINISHED_FLOOR_LEVEL_M,
    FLOOR_SLAB_THICKNESS_M,
    WINDOW_FRAME_MEMBER_M,
)

logger = logging.getLogger(__name__)
MAX_RUNS = 45_000
MAX_PARTS = 4_000
MAX_FACES = 500_000
FIT_TOLERANCE_PX = 1.0
FIT_MAX_DISPLACEMENT_PX = 1.0
FIT_TILE_SIZE_PX = 64
FIT_WIDTH_AGREEMENT_PX = 0.1  # The analytic diagonal raster differs by 0.058 px.
FIT_MAX_RELATIVE_THICKNESS_DISPLACEMENT = 0.25
FIT_MAX_RELATIVE_RUN_DISPLACEMENT = 0.02
DEFAULT_WALL_HEIGHT_M = DEFAULT_VERTICAL_DIMENSIONS["wall_height"]
DEFAULT_DOOR_HEAD_HEIGHT_M = DEFAULT_VERTICAL_DIMENSIONS["door_head_height"]
DEFAULT_WINDOW_SILL_HEIGHT_M = DEFAULT_VERTICAL_DIMENSIONS["window_sill_height"]
DEFAULT_WINDOW_HEAD_HEIGHT_M = DEFAULT_VERTICAL_DIMENSIONS["window_head_height"]
WINDOW_RAIL_HEIGHT_M = WINDOW_FRAME_MEMBER_M
COLORS = {
    "wall": [184, 192, 204, 255],
    "window": [56, 189, 248, 255],
    "floor": [229, 211, 179, 255],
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


def _line_parts(shape):
    if shape.is_empty:
        return []
    if shape.geom_type in ("LineString", "LinearRing", "Point"):
        return [shape]
    return [part for child in shape.geoms for part in _line_parts(child)]


def _wall_cross_sections(part, direction):
    normal = np.array([-direction[1], direction[0]])
    points = np.asarray(part.exterior.coords[:-1])
    along = points @ direction
    across = points @ normal
    start, end = float(along.min()), float(along.max())
    length = end - start
    if length <= 0:
        return None

    count = min(25, max(9, int(length / 8)))
    sections = []
    for u in np.linspace(start + length * 0.15, end - length * 0.15, count):
        line = LineString(
            [
                u * direction + (float(across.min()) - 1) * normal,
                u * direction + (float(across.max()) + 1) * normal,
            ]
        )
        intervals = []
        for segment in _line_parts(part.intersection(line)):
            values = np.asarray(segment.coords) @ normal
            if len(values) > 1:
                intervals.append((float(values.min()), float(values.max())))
        intervals.sort()
        merged = []
        for low, high in intervals:
            if merged and low <= merged[-1][1] + 1e-7:
                merged[-1] = (merged[-1][0], max(merged[-1][1], high))
            else:
                merged.append((low, high))
        if len(merged) == 1 and merged[0][1] > merged[0][0]:
            low, high = merged[0]
            sections.append((float(u), low, high))
    return sections


def _fit_continuous_oblique_wall(shape, domain):
    parts = polygons(shape)
    if len(parts) != 1 or parts[0].interiors:
        return None
    part = parts[0]
    if part.boundary.intersection(domain.boundary).length > 1e-8:
        return None

    corners = np.asarray(part.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    direction = sides[np.argmax(lengths)] / lengths.max()
    angle = _oblique_angle(part)
    if angle is None or angle < 2 or angle > 88 or 44 <= angle <= 46:
        return None
    if lengths.max() < FIT_TILE_SIZE_PX:
        return None

    sections = _wall_cross_sections(part, direction)
    if sections is None or len(sections) < 7:
        return None
    sections = np.asarray(sections)
    widths = sections[:, 2] - sections[:, 1]
    thickness = float(np.median(widths))
    width_mad = float(np.median(np.abs(widths - thickness)))
    if width_mad > max(0.35, thickness * 0.1):
        return None

    centers = (sections[:, 1] + sections[:, 2]) / 2
    slope = float(np.polyfit(sections[:, 0], centers, 1)[0])
    direction = direction + slope * np.array([-direction[1], direction[0]])
    direction /= np.linalg.norm(direction)
    if np.dot(direction, sides[np.argmax(lengths)] / lengths.max()) < 0:
        direction *= -1

    sections = _wall_cross_sections(part, direction)
    if sections is None or len(sections) < 7:
        return None
    sections = np.asarray(sections)
    widths = sections[:, 2] - sections[:, 1]
    thickness = float(np.median(widths))
    if np.median(np.abs(widths - thickness)) > max(0.35, thickness * 0.1):
        return None
    low, high = float(np.median(sections[:, 1])), float(np.median(sections[:, 2]))
    if high - low <= 1:
        return None

    points = np.asarray(part.exterior.coords[:-1])
    along = points @ direction
    start, end = float(along.min()), float(along.max())
    length = end - start
    area_width = part.area / length if length > 0 else 0
    if length < FIT_TILE_SIZE_PX or abs((high - low) - area_width) > max(
        FIT_WIDTH_AGREEMENT_PX, thickness * 0.1
    ):
        return None
    center = (low + high) / 2
    low, high = center - area_width / 2, center + area_width / 2
    fitted = Polygon(
        [
            start * direction + low * np.array([-direction[1], direction[0]]),
            end * direction + low * np.array([-direction[1], direction[0]]),
            end * direction + high * np.array([-direction[1], direction[0]]),
            start * direction + high * np.array([-direction[1], direction[0]]),
        ]
    )
    max_displacement = min(
        FIT_MAX_DISPLACEMENT_PX,
        FIT_MAX_RELATIVE_THICKNESS_DISPLACEMENT * thickness,
        FIT_MAX_RELATIVE_RUN_DISPLACEMENT * length,
    )
    if (
        not fitted.is_valid
        or part.hausdorff_distance(fitted) > max_displacement + 1e-8
    ):
        return None
    return fitted


def _wall_displacement_is_safe(before, after):
    before_parts, after_parts = polygons(before), polygons(after)
    if len(before_parts) != len(after_parts):
        return False
    unmatched = after_parts.copy()
    for part in before_parts:
        if not unmatched:
            return False
        match = min(
            unmatched,
            key=lambda candidate: part.centroid.distance(candidate.centroid),
        )
        unmatched.remove(match)
        corners = np.asarray(part.minimum_rotated_rectangle.exterior.coords[:4])
        lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
        thickness, run = float(lengths.min()), float(lengths.max())
        limit = min(
            FIT_MAX_DISPLACEMENT_PX,
            FIT_MAX_RELATIVE_THICKNESS_DISPLACEMENT * thickness,
            FIT_MAX_RELATIVE_RUN_DISPLACEMENT * run,
        )
        if part.hausdorff_distance(match) > limit + 1e-8:
            return False
    return True


def _crosses_fit_tile(part):
    x0, y0, x1, y1 = part.bounds
    return (
        int(np.floor(x0 / FIT_TILE_SIZE_PX))
        != int(np.floor(x1 / FIT_TILE_SIZE_PX))
        or int(np.floor(y0 / FIT_TILE_SIZE_PX))
        != int(np.floor(y1 / FIT_TILE_SIZE_PX))
    )


def _refine_axis_aligned_wall_edges(fitted, domain):
    walls = polygons(fitted[1])
    refined = []
    for part in walls:
        angle = _oblique_angle(part)
        if (
            not _crosses_fit_tile(part)
            or angle is None
            or min(angle, abs(90 - angle)) > 2
        ):
            refined.append(part)
            continue
        candidate = part.simplify(
            FIT_TOLERANCE_PX,
            preserve_topology=True,
        )
        if (
            candidate.is_empty
            or not candidate.is_valid
            or len(polygons(candidate)) != 1
            or len(polygons(candidate)[0].interiors) != len(part.interiors)
            or not _wall_displacement_is_safe(part, candidate)
        ):
            refined.append(part)
            continue
        refined.append(candidate)

    wall_candidate = unary_union(refined)
    if (
        not wall_candidate.is_valid
        or len(polygons(wall_candidate)) != len(walls)
        or wall_candidate.intersection(unary_union([fitted[2], fitted[3]])).area
        > 1e-8
    ):
        return fitted

    candidate = dict(fitted)
    candidate[1] = wall_candidate
    candidate[4] = fitted[4].difference(wall_candidate)
    candidate[0] = domain.difference(
        unary_union([candidate[1], candidate[2], candidate[3], candidate[4]])
    )
    for cls in range(5):
        before, after = fitted[cls], candidate[cls]
        if (
            not after.is_valid
            or len(polygons(before)) != len(polygons(after))
            or sum(len(part.interiors) for part in polygons(before))
            != sum(len(part.interiors) for part in polygons(after))
        ):
            return fitted
    for left in range(5):
        for right in range(left + 1, 5):
            if (
                (_shared_length(fitted[left], fitted[right]) > 1e-8)
                != (_shared_length(candidate[left], candidate[right]) > 1e-8)
            ):
                return fitted
    for cls in (2, 3):
        for opening in polygons(fitted[cls]):
            was_hosted = host_ends(opening, fitted[1])
            if was_hosted != host_ends(opening, candidate[1]):
                return fitted
    return candidate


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
    fitted = _refine_axis_aligned_wall_edges(fitted, domain)

    other_classes = unary_union([fitted[2], fitted[3], fitted[4]])
    refined_walls = []
    for part in polygons(fitted[1]):
        candidate = _fit_continuous_oblique_wall(part, domain)
        if (
            candidate is not None
            and candidate.intersection(other_classes).area <= 1e-8
        ):
            refined_walls.append(candidate)
        else:
            refined_walls.append(part)
    wall_candidate = unary_union(refined_walls)
    if (
        wall_candidate.is_valid
        and len(polygons(wall_candidate)) == len(polygons(fitted[1]))
        and all(
            not host_ends(opening, fitted[1])
            or host_ends(opening, wall_candidate)
            for cls in (2, 3)
            for opening in polygons(fitted[cls])
        )
    ):
        fitted[1] = wall_candidate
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

    face_extents = []
    for endpoint, direction in ((u0, 1), (u1, -1)):
        candidates = []
        for offset in offsets:
            for u in (endpoint + direction * offset, endpoint - direction * offset):
                section = local_walls.intersection(
                    LineString([(u, wall_bounds[1] - 1), (u, wall_bounds[3] + 1)])
                )
                intervals = []
                for part in _line_parts(section):
                    values = np.asarray(part.coords)[:, 1]
                    low, high = float(values.min()), float(values.max())
                    if high >= v0 - 1.0 and low <= v1 + 1.0:
                        intervals.append((low, high))
                if intervals:
                    low = min(start for start, _ in intervals)
                    high = max(end for _, end in intervals)
                    if min_face_width <= high - low <= max_face_width:
                        # Inside the gap this section may contain only a thin
                        # residual wall skin. Include the detected aperture
                        # itself when measuring the full wall depth.
                        low, high = min(low, v0), max(high, v1)
                        if high - low <= max_face_width:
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


def _window_cut_footprint(opening, walls):
    """Include wall skins left behind the fitted reveal anywhere along its span."""
    faces = opening["wall_faces"]
    axis = opening["axis"]
    depth = opening["depth_px"]
    dx, dy = -axis[1] * depth, axis[0] * depth
    sides = [translate(faces, xoff=s * dx, yoff=s * dy) for s in (-1, 1)]
    search = unary_union(sides).convex_hull
    remnants = []
    for part in polygons(walls.intersection(search).difference(faces)):
        if part.distance(faces) > min(1.0, depth * 0.2):
            continue
        # A partition crossing the search band continues beyond the host.
        normal = np.asarray([-axis[1], axis[0]])
        if np.ptp(np.asarray(part.exterior.coords) @ normal) >= depth - 1e-7:
            continue
        remnants.append(part)
    return unary_union([faces, *remnants])


def _window_frame_members(wall_faces, axis, scale, sill, head):
    """Return four non-overlapping frame footprints clipped to the host-wall depth."""
    direction = np.asarray(axis, dtype=float)

    def to_local(x, y, z=None):
        x, y = np.asarray(x), np.asarray(y)
        return (
            x * direction[0] + y * direction[1],
            -x * direction[1] + y * direction[0],
        )

    def from_local(u, v, z=None):
        u, v = np.asarray(u), np.asarray(v)
        return (
            u * direction[0] - v * direction[1],
            u * direction[1] + v * direction[0],
        )

    local_faces = transform_geometry(to_local, wall_faces)
    u0, v0, u1, v1 = local_faces.bounds
    width_m = (u1 - u0) * scale
    opening_height_m = head - sill
    member_m = min(
        WINDOW_FRAME_MEMBER_M,
        width_m / 3,
        opening_height_m / 3,
    )
    member_px = member_m / scale
    if member_px <= 0 or u1 - u0 <= 2 * member_px:
        raise Problem("window_frame_unresolved", 422)

    def strip(start, end):
        return local_faces.intersection(box(start, v0 - 1e-8, end, v1 + 1e-8))

    members = (
        (strip(u0, u0 + member_px), sill + member_m, head - member_m),
        (strip(u1 - member_px, u1), sill + member_m, head - member_m),
        (local_faces, sill, sill + member_m),
        (local_faces, head - member_m, head),
    )
    return [
        (transform_geometry(from_local, shape), bottom, top)
        for shape, bottom, top in members
        if not shape.is_empty and top > bottom
    ]


def opening_to_wall_faces(opening, walls):
    return _opening_wall_face_geometry(opening, walls)[0]


def _trusted_opening_faces(opening):
    """Regularized openings already span the full host-wall depth; no resolving needed."""
    coords = np.asarray(opening.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(coords, -1, axis=0) - coords
    lengths = np.linalg.norm(sides, axis=1)
    return opening, sides[np.argmax(lengths)] / lengths.max(), float(lengths.max())


class _SheetShapes(dict):
    """A sheet can contain both CAD-fitted and raster-fitted openings."""


def _split_sheet(labels):
    # Only split across completely empty gutters. Each side must contain
    # enough floor and wall to represent a plan, rather than a stray mark.
    best = None
    for axis in (0, 1):
        occupied = np.flatnonzero(np.any(labels, axis=1-axis))
        for i in np.flatnonzero(np.diff(occupied) >= 9):
            gap = int(occupied[i+1] - occupied[i])
            cut = int(occupied[i] + gap // 2)
            if min(cut, labels.shape[axis] - cut) >= 48 and (best is None or gap > best[0]):
                a, b = np.split(labels, [cut], axis=axis)
                if all(np.any(side == 1) and np.count_nonzero(side == 4) >= 256 for side in (a,b)):
                    best = (gap, axis, cut)
    return best


def plan_shapes(labels, regularize=True):
    """One shared source of plan geometry for review, validation and extrusion.

    Opening ids hash the opening geometry, so every caller must use this same function or
    ids shown in review will not match the ids the geometry stage looks up.

    Regularization is an improvement, never a requirement: if it declines the plan (the
    reason is logged) or fails for any reason, the original geometry is used.
    """
    if regularize:
        split = _split_sheet(labels)
        if split:
            _, axis, cut = split
            first, second = np.split(labels, [cut], axis=axis)
            parts = [(plan_shapes(first), 0, 0),
                     (plan_shapes(second), cut if axis == 1 else 0, cut if axis == 0 else 0)]
            combined = _SheetShapes()
            combined.trusted_ids = set()
            for cls in range(1, 5):
                pieces = []
                for shapes, dx, dy in parts:
                    for poly in polygons(shapes[cls]):
                        moved = translate(poly, dx, dy)
                        pieces.append(moved)
                        if cls in (2, 3) and (getattr(shapes, "trusted_openings", False)
                                or poly.normalize().wkb in getattr(shapes, "trusted_ids", ())):
                            combined.trusted_ids.add(moved.normalize().wkb)
                combined[cls] = unary_union(pieces)
            return combined
        report = {}
        try:
            result = regularize_labels(labels)
        except Exception:
            logger.exception("regularize_failed")
            result = None
        if result is not None:
            report = result.report
            logger.info("regularized %s", result.report)
            return result.shapes
        logger.info("regularize_declined %s", report)
    original = footprints(labels)
    if regularize:
        try:
            smoothed = smooth_complex_plan(labels, original)
            if smoothed is not None:
                logger.info("regularized_complex %s", smoothed.report)
                return smoothed.shapes
        except Exception:
            logger.exception("complex_regularize_failed")
    return fit_boundaries(labels, original)


def _hosted_openings(shapes, mask_revision):
    hosted = []
    claimed_faces = []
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
            try:
                faces, axis, width_px = (
                    _trusted_opening_faces(opening)
                    if (getattr(shapes, "trusted_openings", False)
                        or opening.normalize().wkb in getattr(shapes, "trusted_ids", ()))
                    else _opening_wall_face_geometry(opening, shapes[1])
                )
            except Problem as problem:
                if problem.code != "opening_host_faces_unresolved":
                    raise
                logger.warning("opening_host_faces_unresolved: skipping opening %s", opening.bounds)
                continue
            if any(faces.intersection(previous).area > 1e-8 for previous in claimed_faces):
                logger.warning("overlapping_openings: skipping opening %s", opening.bounds)
                continue
            claimed_faces.append(faces)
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


def fitted_outline_from_shapes(shapes, mask_revision=1):
    """Return bounded outlines using the same fitted host faces as extrusion."""
    resolved = {cls: shapes[cls] for cls in range(1, 5)}
    hosted = _hosted_openings(shapes, mask_revision)
    for cls in (2, 3):
        matching = [opening for opening in hosted if opening["class_id"] == cls]
        if matching:
            original = unary_union([opening["opening"] for opening in matching])
            resolved[cls] = unary_union(
                [
                    *(opening["wall_faces"] for opening in matching),
                    shapes[cls].difference(original),
                ]
            )

    boundaries = []
    for cls in range(1, 5):
        polygons_payload = []
        for part in polygons(resolved[cls]):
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
    hosted_ids = {opening["opening_id"] for opening in _hosted_openings(shapes, mask_revision)}
    for cls in (2, 3):
        kind = "door" if cls == 2 else "window"
        for opening in polygons(shapes[cls]):
            if opening.is_empty or opening.area <= 1e-8:
                continue
            identity = hashlib.sha256(kind.encode() + b":" + opening.wkb).hexdigest()[:20]
            if f"r{mask_revision}-{kind}-{identity}" in hosted_ids:
                continue
            center = np.asarray(opening.centroid.coords[0], dtype=float)
            min_x, min_y, max_x, max_y = opening.bounds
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
    return hosted_openings_from_shapes(plan_shapes(labels), mask_revision)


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
    shapes = plan_shapes(labels)
    try:
        scene, warnings = build_scene_from_shapes(
            shapes, scale, dimensions, opening_overrides, mask_revision
        )
    except Problem as problem:
        if not isinstance(shapes, PlanShapes):
            raise
        # A regularized plan must never turn a buildable plan into a failed job.
        logger.warning("regularized_build_failed %s; using original geometry", problem.code)
        shapes = plan_shapes(labels, regularize=False)
        return build_scene_from_shapes(
            shapes, scale, dimensions, opening_overrides, mask_revision
        )
    skipped = getattr(shapes, "report", {}).get("openings_skipped", 0)
    if skipped:
        warnings = sorted({*warnings, "openings_not_placed"})
    return scene, warnings


def build_scene_from_shapes(
    shapes, scale, dimensions=None, opening_overrides=None, mask_revision=1
):
    scene, warnings = trimesh.Scene(), set()
    faces = 0
    openings = _hosted_openings(shapes, mask_revision)
    dimensions = resolve_vertical_dimensions(
        dimensions or {}, opening_overrides or {}, openings
    )

    def add(shape, base, top, role, subdivision=0):
        nonlocal faces
        if top < base:
            raise Problem("invalid_vertical_dimension", 422)
        if top == base:
            return
        for part in polygons(shape):
            if len(scene.geometry) >= MAX_PARTS or len(part.exterior.coords) > MAX_RUNS:
                raise Problem("geometry_limit", 422)
            # Vertices that are collinear only up to floating-point noise (any edge that is not
            # axis-aligned) and duplicates ~1e-8 px apart become zero-area triangles once scaled
            # to metres. 1e-6 / 1e-4 px are still far below any real feature.
            part = part.simplify(1e-6, preserve_topology=True)
            part = remove_repeated_points(part, tolerance=1e-4)
            if not part.is_valid:
                raise Problem("invalid_geometry", 422)
            # Clipping a fitted opening can leave subpixel edges that collapse
            # during triangulation or OBJ vertex merging. Retry locally before
            # abandoning the entire reviewed plan.
            for grid in (0, 0.001, 0.01, 0.05):
                candidate = set_precision(part, grid) if grid else part
                if (not isinstance(candidate, Polygon) or candidate.is_empty
                        or len(candidate.interiors) != len(part.interiors)):
                    continue
                mesh = trimesh.creation.extrude_polygon(
                    candidate, height=top - base, engine="earcut"
                )
                mesh.apply_scale([scale, scale, 1])
                if mesh.is_watertight and mesh.nondegenerate_faces().all():
                    break
            else:
                if subdivision >= 2:
                    raise Problem("invalid_or_oversized_mesh", 422)
                if subdivision == 1:
                    for triangle in polygons(constrained_delaunay_triangles(part)):
                        add(triangle, base, top, role, 2)
                    continue
                x0, y0, x1, y1 = part.bounds
                if x1 - x0 >= y1 - y0:
                    mid = (x0 + x1) / 2
                    halves = (box(x0,y0,mid,y1), box(mid,y0,x1,y1))
                else:
                    mid = (y0 + y1) / 2
                    halves = (box(x0,y0,x1,mid), box(x0,mid,x1,y1))
                for half in halves:
                    add(part.intersection(half), base, top, role, subdivision + 1)
                continue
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
    cut_footprints = [
        _window_cut_footprint(opening, shapes[1])
        if opening["kind"] == "window" else opening["wall_faces"]
        for opening in openings
    ]
    wall_shape = (
        shapes[1].difference(
            unary_union(
                [
                    opening.buffer(OPENING_CUT_OVERLAP_M / scale, join_style="mitre")
                    for opening in cut_footprints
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

    add(
        shapes[4],
        FINISHED_FLOOR_LEVEL_M - FLOOR_SLAB_THICKNESS_M,
        FINISHED_FLOOR_LEVEL_M,
        "floor",
    )
    add(wall_shape, 0, dimensions["wall_height"], "wall")
    if shapes[4].is_empty:
        warnings.add("floor_missing")
    for opening, cut in zip(openings, cut_footprints):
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
            add(cut, 0, sill, "wall")
            for frame_shape, bottom, top in _window_frame_members(
                wall_faces, opening["axis"], scale, sill, head
            ):
                add(frame_shape, bottom, top, "window")
            add(cut, head, dimensions["wall_height"], "wall")
    if not scene.geometry:
        raise Problem("insufficient_geometry", 422)
    return scene, sorted(warnings)


def export_scene(scene, fmt):
    import io

    for mesh in scene.geometry.values():
        mesh.vertex_normals = mesh.vertex_normals
    if fmt == "glb":
        data = scene.export(file_type="glb")
    elif fmt == "obj":
        data = scene.export(file_type="obj", include_color=True, digits=14).encode()
    else:
        raise ValueError("Unsupported mesh format")
    if len(data) > 64 * 1024 * 1024:
        raise Problem("mesh_limit", 422)
    if fmt == "obj":
        check = trimesh.load(
            io.BytesIO(data),
            file_type=fmt,
            force="scene",
            process=True,
            split_objects=True,
        )
        if not all(mesh.is_watertight for mesh in check.geometry.values()):
            raise Problem("invalid_mesh", 422)
    else:
        check = trimesh.load(
            io.BytesIO(data), file_type=fmt, force="scene", process=False
        )
    if (
        not check.geometry
        or not np.isfinite(check.bounds).all()
        or not np.allclose(check.bounds, scene.bounds, atol=1e-5)
    ):
        raise Problem("invalid_mesh", 422)
    return data


def generate_obj_from_mask(mask_path, output_obj_path, verbose=True):
    labels = read_mask(mask_path)
    scene, _ = build_scene(labels, ESTIMATED_LONGEST_SIDE_M / max(labels.shape))
    Path(output_obj_path).write_bytes(export_scene(scene, "obj"))
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mask")
    parser.add_argument("out")
    args = parser.parse_args()
    generate_obj_from_mask(args.mask, args.out)
