"""CAD-style regularization of a segmentation label mask (rectilinear plans).

The model mask is noisy: edges wobble by a pixel or two, wall thickness drifts along
a wall, and door/window depth follows whatever the raster happened to do. The old
pipeline vectorized that faithfully (<= 1 px of simplification), so every wobble
reached the mesh.

This stage rebuilds the plan the way a CAD user would draw it:

  1. estimate the dominant wall thickness from run lengths,
  2. smooth the labels, then find straight horizontal / vertical wall bands,
  3. give every band an exact thickness and snap parallel centerlines together,
  4. close corners and T-junctions cleanly,
  5. place each door/window as a rectangle that spans the host wall's full depth,
  6. derive the floor from the rooms the walls enclose.

It returns shapes in the same {1: wall, 2: door, 3: window, 4: floor} format that
build_scene_from_shapes() already consumes (pixel units, pixel centres at integers).
If the plan is not rectilinear or any safety check fails it returns None and the
caller keeps using the existing fit_boundaries() path.
"""

from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import ndimage as ndi
from shapely import box, unary_union
from shapely.geometry import Polygon, LineString
from shapely.ops import polygonize, linemerge

WALL, DOOR, WINDOW, FLOOR = 1, 2, 3, 4

SMOOTH_SIGMA_REL = 0.06  # label smoothing, relative to wall thickness
BAND_MIN_THICKNESS_REL = 0.5  # opening rectangle height, relative to thickness
BAND_MIN_LENGTH_REL = 1.6  # opening rectangle length, relative to thickness
THICKNESS_TOL_REL = 0.2  # thicknesses closer than this merge into one value
CENTER_TOL_REL = 0.4  # parallel centrelines closer than this merge
JOIN_TOL_REL = 0.5  # reach used to close corners and T-junctions
MIN_THICKNESS_PX = 4.0  # below this the mask is too coarse to regularize
MANHATTAN_MAX_UNEXPLAINED = 0.08  # wall area that may be neither H nor V
MIN_IOU = 0.85  # regularized walls must still match the mask this well
MAX_OPENING_STRIP_REL = 1.6  # opening blobs thicker than this are not wall strips
BRIDGE_MAX_GAP_REL = 8.0  # largest wall gap bridged for floor enclosure, relative to thickness
PEAK_MIN_SHARE = 0.15  # a thickness counts when it is this common vs the most common
MIN_PIER_REL = 0.5  # wall kept between neighbouring openings, relative to thickness


class PlanShapes(dict):
    """{1: wall, 2: door, 3: window, 4: floor}. Openings already span the full wall depth."""

    trusted_openings = True


@dataclass
class Regularized:
    shapes: dict
    report: dict = field(default_factory=dict)


def _polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    return [part for child in getattr(geometry, "geoms", []) for part in _polygon_parts(child)]


def _square_near_axial_edges(lines, tolerance, thickness):
    """Align long nearly axial runs, sharing vertex positions at every junction.

    Genuine diagonals and short details do not vote for an axis. Limit the total
    displacement of each cluster so a series of small slopes cannot drift.
    """
    coords = [list(line.coords) for line in lines]
    points = sorted({p for ring in coords for p in ring})
    indices = {p: i for i, p in enumerate(points)}
    result = np.asarray(points, dtype=float)
    for axis in (0, 1):
        parent = list(range(len(points)))
        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for ring in coords:
            for a, b in zip(ring, ring[1:]):
                along = abs(a[1-axis] - b[1-axis])
                across = abs(a[axis] - b[axis])
                # Short wall ends and the returns next to openings also need
                # square faces. Limit their correction to raster-scale drift.
                long_run = along >= 3 * thickness and across <= min(2*tolerance, along*0.06)
                wall_end = along >= 0.65 * thickness and across <= min(1.5, tolerance, along*0.15)
                if long_run or wall_end:
                    parent[root(indices[a])] = root(indices[b])
        groups = {}
        for i in range(len(points)):
            groups.setdefault(root(i), []).append(i)
        for group in groups.values():
            values = np.asarray([points[i][axis] for i in group])
            target = float(np.median(values))
            if np.max(abs(values-target)) <= tolerance:
                result[group, axis] = target
    return [LineString([result[indices[p]] for p in ring]) for ring in coords]


def smooth_complex_plan(labels, shapes):
    """Simplify shared boundaries without requiring enclosed, Manhattan-only rooms.

    Unlike CAD reconstruction this keeps the existing topology and opening geometry.
    Tolerance follows wall thickness, not image dimensions or overall plan size.
    Return None if any displacement, topology, or coverage check fails.
    """
    estimate = estimate_thickness(np.isin(labels, (WALL, DOOR, WINDOW)))
    if estimate is None or estimate[0] < MIN_THICKNESS_PX:
        return None
    thickness = estimate[0]
    tolerances = [min(6.0, max(1.5, thickness * factor)) for factor in (0.32, 0.24, 0.16)]
    height, width = labels.shape
    domain = box(-0.5, -0.5, width - 0.5, height - 0.5)
    source = {0: domain.difference(unary_union(list(shapes.values()))), **shapes}
    # Node shared edges first: raster unions can have unmatched collinear vertices.
    regions = list(polygonize(unary_union([
        geometry.boundary for geometry in source.values() if not geometry.is_empty
    ])))
    classes = []
    for region in regions:
        point = region.representative_point()
        x = min(width - 1, max(0, int(np.floor(point.x + 0.5))))
        y = min(height - 1, max(0, int(np.floor(point.y + 0.5))))
        classes.append(int(labels[y, x]))
    if not regions or len(regions) > 45000 or not shapely.coverage_is_valid(regions):
        return None

    # Fit shared edge chains by distance first. Area-based coverage simplification
    # alone retains long shallow raster steps even on otherwise straight walls.
    chains = linemerge(unary_union([region.boundary for region in regions]))
    for tolerance in dict.fromkeys(tolerances):
        try:
            lines = [
                chain.simplify(tolerance, preserve_topology=True)
                for chain in getattr(chains, "geoms", [chains])
            ]
            for fitted, mode in (( _square_near_axial_edges(lines, tolerance, thickness), "shared_edge_axis_fitting"),
                                 (lines, "shared_edge_line_fitting")):
                straight = list(polygonize(unary_union(fitted)))
                if straight and shapely.coverage_is_valid(straight):
                    candidates = {cls: [] for cls in source}
                    for region in straight:
                        owner = max(source, key=lambda cls: region.intersection(source[cls]).area)
                        candidates[owner].append(region)
                    result = _validate_smoothed_coverage(
                        {cls: unary_union(parts) for cls, parts in candidates.items()},
                        source, shapes, tolerance, thickness, domain,
                    )
                    if result is not None:
                        result.report["mode"] = mode
                        return result
        except shapely.GEOSException:
            continue
    # Try all validated line fits before accepting an area-only simplification.
    for tolerance in dict.fromkeys(tolerances):
        try:
            result = _smooth_coverage_at_tolerance(
                regions, classes, source, shapes, tolerance, estimate[0], domain
            )
        except shapely.GEOSException:
            # A narrow junction can fail at one strength while remaining valid
            # at the next, less aggressive tolerance.
            continue
        if result is not None:
            return result
    return None


def _smooth_coverage_at_tolerance(regions, classes, source, shapes, tolerance, thickness, domain):
    simplified = shapely.coverage_simplify(regions, tolerance, simplify_boundary=False)
    if not shapely.coverage_is_valid(simplified):
        return None
    candidates = {
        cls: unary_union([part for part, owner in zip(simplified, classes) if owner == cls])
        for cls in source
    }
    return _validate_smoothed_coverage(candidates, source, shapes, tolerance, thickness, domain)


def _validate_smoothed_coverage(candidates, source, shapes, tolerance, thickness, domain):
    # Keep jambs, sills, piers, and opening IDs exactly as reviewed. All classes use
    # the same protected area so the join remains a partition without cracks.
    protected = unary_union([shapes[DOOR], shapes[WINDOW]]).buffer(
        max(1.5, thickness * 0.25), join_style="mitre"
    )
    if not protected.is_empty:
        candidates = {
            cls: unary_union([candidate.difference(protected), source[cls].intersection(protected)])
            for cls, candidate in candidates.items()
        }
    candidates = {cls: shapely.set_precision(unary_union(_polygon_parts(geometry)), 0.000001)
                  for cls, geometry in candidates.items()}
    for cls, before in source.items():
        after = candidates[cls]
        old_parts, new_parts = _polygon_parts(before), _polygon_parts(after)
        if (not after.is_valid or len(old_parts) != len(new_parts)
                or sum(len(p.interiors) for p in old_parts) != sum(len(p.interiors) for p in new_parts)):
            return None
        if not before.is_empty:
            if shapely.hausdorff_distance(before, after) > tolerance + 1e-6:
                return None
            if before.intersection(after).area / max(before.union(after).area, 1e-9) < 0.92:
                return None
    all_parts = [part for geometry in candidates.values() for part in _polygon_parts(geometry)]
    union = unary_union(all_parts)
    # Clipping at the protected boundary may introduce extra collinear vertices;
    # compare actual areas rather than requiring identical edge segmentation.
    if (sum(part.area for part in all_parts) - union.area > 1e-6
            or union.symmetric_difference(domain).area > 1e-6):
        return None
    for left in range(5):
        for right in range(left + 1, 5):
            if source[left].is_empty or source[right].is_empty:
                continue
            before_touch = source[left].boundary.intersection(source[right].boundary).length > 1e-8
            after_touch = candidates[left].boundary.intersection(candidates[right].boundary).length > 1e-8
            if before_touch != after_touch:
                return None
    return Regularized(
        {cls: candidates[cls] for cls in range(1, 5)},
        {"mode": "shared_boundary_smoothing", "tolerance_px": tolerance},
    )


@dataclass
class Band:
    axis: str  # "h" runs along x, "v" runs along y
    c: float  # centreline coordinate across the band
    t: float  # thickness
    a0: float  # start along the band
    a1: float  # end along the band

    def rect(self):
        h = self.t / 2
        if self.axis == "h":
            return box(self.a0, self.c - h, self.a1, self.c + h)
        return box(self.c - h, self.a0, self.c + h, self.a1)


def _odd(value):
    value = round(value)
    return value + 1 - value % 2


def _run_lengths(mask):
    """Lengths of every True run along rows (call on mask.T for columns)."""
    padded = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
    delta = np.diff(padded, axis=1)
    starts = np.nonzero(delta == 1)[1]
    ends = np.nonzero(delta == -1)[1]
    return ends - starts


def estimate_thickness(band):
    """Thinnest and thickest wall thickness: the modes of the first and last histogram peaks.

    Across-wall run lengths pile up at each real wall thickness, while along-wall runs are
    spread thinly over many lengths. A plan with one wall thickness returns (t, t).
    """
    hi = max(8, int(0.25 * min(band.shape)))
    counts = np.zeros(hi + 1, np.int64)
    for arr in (band, band.T):
        lengths = _run_lengths(arr)
        lengths = lengths[(lengths >= 3) & (lengths <= hi)]
        counts += np.bincount(lengths, minlength=hi + 1)
    if counts.sum() == 0:
        return None
    smooth = np.convolve(counts, np.ones(3), mode="same")
    strong = smooth >= PEAK_MIN_SHARE * smooth.max()
    strong[:3] = False
    peaks, start = [], None
    for i, flag in enumerate(np.append(strong, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            peaks.append(start + int(np.argmax(smooth[start:i])))
            start = None
    return float(peaks[0]), float(peaks[-1])


def clean_labels(labels, sigma):
    """Majority vote of Gaussian-smoothed one-hot masks removes specks and 1-2 px bumps."""
    best = np.full(labels.shape, -1.0, np.float32)
    out = np.zeros(labels.shape, np.uint8)
    for cls in range(5):
        score = ndi.gaussian_filter((labels == cls).astype(np.float32), sigma)
        better = score > best
        out[better] = cls
        best[better] = score[better]
    return out


def _open_rect(mask, rows, cols):
    """Binary opening by a rows x cols rectangle, as two cheap separable passes."""
    data = mask.astype(np.uint8)
    data = ndi.minimum_filter1d(data, cols, axis=1, mode="constant", cval=1)
    data = ndi.minimum_filter1d(data, rows, axis=0, mode="constant", cval=1)
    data = ndi.maximum_filter1d(data, cols, axis=1, mode="constant", cval=0)
    data = ndi.maximum_filter1d(data, rows, axis=0, mode="constant", cval=0)
    return data.astype(bool)


def _bands_from_mask(opened, axis, min_length):
    """One Band per connected strip; edges are medians, so local wobble does not count."""
    labelled, _ = ndi.label(opened)
    bands = []
    for index, sl in enumerate(ndi.find_objects(labelled), 1):
        sub = labelled[sl] == index
        cols = np.flatnonzero(sub.any(0))
        rows = np.flatnonzero(sub.any(1))
        if len(cols) < min_length:
            continue
        top = sub.argmax(0)[cols]
        bottom = sub.shape[0] - 1 - sub[::-1].argmax(0)[cols]
        left = sub.argmax(1)[rows]
        right = sub.shape[1] - 1 - sub[:, ::-1].argmax(1)[rows]
        y0, x0 = sl[0].start, sl[1].start
        top_edge = float(np.median(top)) + y0 - 0.5
        bottom_edge = float(np.median(bottom)) + y0 + 0.5
        bands.append(
            Band(
                axis,
                (top_edge + bottom_edge) / 2,
                bottom_edge - top_edge,
                float(np.median(left)) + x0 - 0.5,
                float(np.median(right)) + x0 + 0.5,
            )
        )
    return bands


def _cluster(values, tol, weights):
    """Single-linkage 1-D clustering with a span cap so chains cannot drift."""
    order = np.argsort(values)
    groups, current = [], [order[0]]
    for i in order[1:]:
        if (
            values[i] - values[current[-1]] <= tol
            and values[i] - values[current[0]] <= 2 * tol
        ):
            current.append(i)
        else:
            groups.append(current)
            current = [i]
    groups.append(current)
    result = np.zeros(len(values))
    for group in groups:
        group = np.asarray(group)
        w = weights[group]
        v = values[group]
        sorter = np.argsort(v)
        cum = np.cumsum(w[sorter])
        median = v[sorter][np.searchsorted(cum, cum[-1] / 2)]
        result[group] = median
    return result


def _snap_bands(bands, t_est, uniform_thickness):
    lengths = np.array([b.a1 - b.a0 for b in bands])
    thickness = np.array([b.t for b in bands])
    if uniform_thickness:
        order = np.argsort(thickness)
        cum = np.cumsum(lengths[order])
        thickness[:] = thickness[order][np.searchsorted(cum, cum[-1] / 2)]
    else:
        thickness = _cluster(thickness, THICKNESS_TOL_REL * t_est, lengths)
    for band, t in zip(bands, thickness):
        band.t = float(t)
    for axis in ("h", "v"):
        group = [b for b in bands if b.axis == axis]
        if not group:
            continue
        centres = _cluster(
            np.array([b.c for b in group]),
            CENTER_TOL_REL * t_est,
            np.array([b.a1 - b.a0 for b in group]),
        )
        for band, c in zip(group, centres):
            band.c = float(c)


def _join_ends(bands, t_est):
    """Close corners with outer faces, bury T-stems at the through-wall's centreline."""
    tol = JOIN_TOL_REL * t_est
    updates = []
    for a in bands:
        for end in (0, 1):
            e = a.a1 if end else a.a0
            sign = 1 if end else -1
            best = None
            for b in bands:
                if b.axis == a.axis or abs(b.c - e) > b.t / 2 + tol:
                    continue
                if not (b.a0 - tol <= a.c <= b.a1 + tol):
                    continue
                through = (b.a0 < a.c - a.t / 2 - tol) and (b.a1 > a.c + a.t / 2 + tol)
                target = b.c if through else b.c + sign * b.t / 2
                score = abs(b.c - e)
                if best is None or score < best[0]:
                    best = (score, target)
            if best is not None:
                updates.append((a, end, best[1]))
    for band, end, value in updates:
        if end:
            band.a1 = value
        else:
            band.a0 = value


def _in_band(xs, ys, band, tol):
    if band.axis == "h":
        return (
            (xs >= band.a0 - tol)
            & (xs <= band.a1 + tol)
            & (np.abs(ys - band.c) <= band.t / 2 + tol)
        )
    return (
        (ys >= band.a0 - tol)
        & (ys <= band.a1 + tol)
        & (np.abs(xs - band.c) <= band.t / 2 + tol)
    )


def _place_openings(clean, bands, t_est):
    """Each door/window becomes a rectangle spanning exactly its host wall's depth.

    Openings never cut into a perpendicular wall, ends that almost touch a perpendicular
    wall snap flush to it, and neighbouring openings keep a minimum pier of wall between
    them. That keeps every opening attached to wall at both ends, which the extrusion
    needs to build its head, sill and frame pieces.
    """
    pier = MIN_PIER_REL * t_est
    min_length = 0.5 * t_est
    skipped = 0
    jobs = []
    for cls in (DOOR, WINDOW):
        labelled, _ = ndi.label(clean == cls, structure=np.ones((3, 3)))
        for index, sl in enumerate(ndi.find_objects(labelled), 1):
            ys, xs = np.nonzero(labelled[sl] == index)
            ys, xs = ys + sl[0].start, xs + sl[1].start
            if len(xs) >= 0.3 * t_est * t_est:
                jobs.append((len(xs), cls, xs.astype(float), ys.astype(float)))

    per_band = {}
    for _, cls, xs, ys in sorted(jobs, key=lambda j: -j[0]):
        counts = [int(_in_band(xs, ys, b, 0.5 * t_est).sum()) for b in bands]
        if not counts or max(counts) < 0.6 * len(xs):
            skipped += 1
            continue
        host = int(np.argmax(counts))
        band = bands[host]
        along, across = (xs, ys) if band.axis == "h" else (ys, xs)
        inside = np.abs(across - band.c) <= band.t / 2 + 0.5
        coords, occupancy = np.unique(along[inside], return_counts=True)
        coords = coords[occupancy >= 0.5 * band.t]
        if len(coords) == 0:
            skipped += 1
            continue
        a0 = max(coords.min() - 0.5, band.a0)
        a1 = min(coords.max() + 0.5, band.a1)

        # Perpendicular walls that reach this wall's depth occupy a strip along it.
        zones = sorted(
            (o.c - o.t / 2, o.c + o.t / 2)
            for o in bands
            if o.axis != band.axis
            and o.a0 - 1 <= band.c + band.t / 2
            and o.a1 + 1 >= band.c - band.t / 2
        )

        # Snap an end that almost touches a perpendicular wall flush against it.
        for z0, z1 in zones:
            if 0 < z0 - a1 < pier:
                a1 = z0
            if 0 < a0 - z1 < pier:
                a0 = z1

        # Never cut into a perpendicular wall; keep the longest remaining stretch.
        pieces = [(a0, a1)]
        for z0, z1 in zones:
            trimmed = []
            for lo, hi in pieces:
                if z1 <= lo or z0 >= hi:
                    trimmed.append((lo, hi))
                    continue
                if lo < z0:
                    trimmed.append((lo, z0))
                if z1 < hi:
                    trimmed.append((z1, hi))
            pieces = trimmed
        if not pieces:
            skipped += 1
            continue
        lo, hi = max(pieces, key=lambda piece: piece[1] - piece[0])
        per_band.setdefault(host, []).append([lo, hi, cls])

    rects = {DOOR: [], WINDOW: []}
    for host, items in per_band.items():
        band = bands[host]
        items.sort(key=lambda item: (item[0], item[1]))
        kept = []
        for item in items:
            if kept and item[1] <= kept[-1][1]:  # fully inside the previous one
                skipped += 1
                continue
            if kept and item[0] - kept[-1][1] < pier:
                mid = (item[0] + kept[-1][1]) / 2
                kept[-1][1] = min(kept[-1][1], mid - pier / 2)
                item[0] = max(item[0], mid + pier / 2)
            kept.append(item)
        for lo, hi, cls in kept:
            if hi - lo < min_length:
                skipped += 1
                continue
            rects[cls].append(Band(band.axis, band.c, band.t, lo, hi).rect())
    return rects, skipped


def _bridge_gaps(bands, t_est, t_max):
    """Rectangles that close small gaps between collinear walls (a door the model missed)."""
    bridges = []
    for axis in ("h", "v"):
        group = sorted((b for b in bands if b.axis == axis), key=lambda b: (b.c, b.a0))
        for i, first in enumerate(group):
            for second in group[i + 1 :]:
                if second.c - first.c > 0.5 * t_est:
                    break
                gap = second.a0 - first.a1
                if 0 < gap <= BRIDGE_MAX_GAP_REL * t_max:
                    t = max(first.t, second.t)
                    bridges.append(Band(axis, (first.c + second.c) / 2, t, first.a1, second.a0).rect())
    return bridges


def _enclosed_rooms(envelope, fx, fy, stride):
    """Interior holes of the wall envelope that the model actually predicted as floor."""
    holes = [
        Polygon(ring)
        for poly in getattr(envelope, "geoms", [envelope])
        for ring in poly.interiors
    ]
    kept, covered = [], 0
    for hole in holes:
        inside = int(shapely.contains_xy(hole, fx, fy).sum())
        if inside * stride * stride >= 0.4 * hole.area:
            kept.append(hole)
            covered += inside
    return kept, covered


def _sample_grid(shape, stride):
    ys, xs = np.mgrid[0 : shape[0] : stride, 0 : shape[1] : stride]
    return xs.ravel().astype(float), ys.ravel().astype(float)


def regularize_labels(labels, uniform_thickness=False):
    """Return Regularized(shapes, report) or None when the plan should use the old path."""
    labels = np.asarray(labels, dtype=np.uint8)
    raw_band = np.isin(labels, (WALL, DOOR, WINDOW))
    if raw_band.sum() == 0:
        return None
    estimate = estimate_thickness(raw_band)
    if estimate is None or estimate[0] < MIN_THICKNESS_PX:
        return None
    # Tolerances follow the thinnest walls (so distinct parallel walls never merge); the
    # strip length follows the thickest (so a thick wall is never mistaken for a short strip).
    t_est, t_max = estimate

    clean = clean_labels(labels, max(1.0, SMOOTH_SIGMA_REL * t_est))

    # Door/window blobs much thicker than a wall (swing arcs, mislabels) are not wall strips.
    band = clean == WALL
    for cls in (DOOR, WINDOW):
        labelled, _ = ndi.label(clean == cls, structure=np.ones((3, 3)))
        for index, sl in enumerate(ndi.find_objects(labelled), 1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if min(h, w) <= MAX_OPENING_STRIP_REL * t_max:
                band[sl] |= labelled[sl] == index

    thin = _odd(max(3, BAND_MIN_THICKNESS_REL * t_est))
    long = _odd(BAND_MIN_LENGTH_REL * t_max)
    horizontal = _open_rect(band, thin, long)
    vertical = _open_rect(band, long, thin)

    min_length = round(BAND_MIN_LENGTH_REL * t_max)
    bands = _bands_from_mask(horizontal, "h", min_length)
    bands += [
        Band("v", b.c, b.t, b.a0, b.a1)
        for b in _bands_from_mask(vertical.T, "h", min_length)
    ]
    if not bands:
        return None

    residual = band & ~(horizontal | vertical)
    labelled, _ = ndi.label(residual)
    pillars, unexplained = [], 0
    for index, sl in enumerate(ndi.find_objects(labelled), 1):
        area = int((labelled[sl] == index).sum())
        if area < 0.1 * t_est * t_est:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if area >= 0.8 * h * w and 0.4 * t_est <= min(h, w) and max(h, w) <= 3 * t_max:
            pillars.append(
                box(sl[1].start - 0.5, sl[0].start - 0.5, sl[1].stop - 0.5, sl[0].stop - 0.5)
            )
        else:
            unexplained += area
    if unexplained > MANHATTAN_MAX_UNEXPLAINED * band.sum():
        return None

    _snap_bands(bands, t_est, uniform_thickness)
    _join_ends(bands, t_est)

    wall_union = unary_union([b.rect() for b in bands] + pillars)
    rects, skipped = _place_openings(clean, bands, t_est)
    # A small diagonal opening must not disappear just because most walls are axial.
    # Let the shared-boundary path retain it instead of accepting a partial rebuild.
    if skipped:
        return None
    doors = unary_union(rects[DOOR]) if rects[DOOR] else Polygon()
    windows = unary_union(rects[WINDOW]) if rects[WINDOW] else Polygon()
    walls = wall_union.difference(unary_union([doors, windows]))

    # Floor = rooms enclosed by the walls (doors/windows count as closed), kept only where
    # the model actually predicted floor. Anything else means the plan is not enclosed.
    envelope = unary_union([wall_union, doors, windows])
    stride = max(1, int(min(labels.shape) // 200))
    fy, fx = np.nonzero(clean[::stride, ::stride] == FLOOR)
    fx, fy = fx.astype(float) * stride, fy.astype(float) * stride
    floor_total = len(fx)
    kept, covered = _enclosed_rooms(envelope, fx, fy, stride)
    bridged = False
    if floor_total and covered < 0.9 * floor_total:
        bridges = _bridge_gaps(bands, t_est, t_max)
        if bridges:
            kept, covered = _enclosed_rooms(unary_union([envelope, *bridges]), fx, fy, stride)
            bridged = True
    if floor_total and covered < 0.9 * floor_total:
        return None
    floor = unary_union(kept + ([doors] if not doors.is_empty else []))

    shapes = PlanShapes()
    for cls, geometry in ((1, walls), (2, doors), (3, windows), (4, floor)):
        geometry = shapely.set_precision(geometry, 0.01)
        shapes[cls] = geometry if geometry.is_valid else shapely.make_valid(geometry)

    # Sanity check against the mask: the clean plan must still be the same plan.
    gx, gy = _sample_grid(labels.shape, max(1, int(min(labels.shape) // 400)))
    truth = band[gy.astype(int), gx.astype(int)]
    pred = shapely.contains_xy(unary_union([walls, doors, windows]), gx, gy)
    iou = float((truth & pred).sum() / max(1, (truth | pred).sum()))
    if iou < MIN_IOU:
        return None

    thicknesses = sorted({round(b.t, 2) for b in bands})
    return Regularized(
        shapes,
        {
            "thickness_estimate_px": [t_est, t_max],
            "thicknesses_px": thicknesses,
            "bands": len(bands),
            "pillars": len(pillars),
            "doors": len(rects[DOOR]),
            "windows": len(rects[WINDOW]),
            "openings_skipped": skipped,
            "wall_gaps_bridged_for_floor": bridged,
            "wall_iou": round(iou, 4),
        },
    )
