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
from shapely.geometry import Polygon

WALL, DOOR, WINDOW, FLOOR = 1, 2, 3, 4

SMOOTH_SIGMA_REL = 0.06  # label smoothing, relative to wall thickness
BAND_MIN_THICKNESS_REL = 0.6  # opening rectangle height, relative to thickness
BAND_MIN_LENGTH_REL = 1.6  # opening rectangle length, relative to thickness
THICKNESS_TOL_REL = 0.2  # thicknesses closer than this merge into one value
CENTER_TOL_REL = 0.4  # parallel centrelines closer than this merge
JOIN_TOL_REL = 0.5  # reach used to close corners and T-junctions
MIN_THICKNESS_PX = 4.0  # below this the mask is too coarse to regularize
MANHATTAN_MAX_UNEXPLAINED = 0.08  # wall area that may be neither H nor V
MIN_IOU = 0.85  # regularized walls must still match the mask this well
MAX_OPENING_STRIP_REL = 1.6  # opening blobs thicker than this are not wall strips


class PlanShapes(dict):
    """{1: wall, 2: door, 3: window, 4: floor}. Openings already span the full wall depth."""

    trusted_openings = True


@dataclass
class Regularized:
    shapes: dict
    report: dict = field(default_factory=dict)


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
    value = int(round(value))
    return value + 1 - value % 2


def _run_lengths(mask):
    """Lengths of every True run along rows (call on mask.T for columns)."""
    padded = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
    delta = np.diff(padded, axis=1)
    starts = np.nonzero(delta == 1)[1]
    ends = np.nonzero(delta == -1)[1]
    return ends - starts


def estimate_thickness(band):
    """Wall thickness = most common short run length across rows and columns."""
    hi = max(8, int(0.25 * min(band.shape)))
    counts = np.zeros(hi + 1, np.int64)
    for arr in (band, band.T):
        lengths = _run_lengths(arr)
        lengths = lengths[(lengths >= 3) & (lengths <= hi)]
        counts += np.bincount(lengths, minlength=hi + 1)
    if counts.sum() == 0:
        return None
    smooth = np.convolve(counts, np.ones(3), mode="same")
    return float(np.argmax(smooth))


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
    """Each door/window becomes a rectangle spanning exactly its host wall's depth."""
    rects = {DOOR: [], WINDOW: []}
    skipped = 0
    placed = []
    jobs = []
    for cls in (DOOR, WINDOW):
        labelled, _ = ndi.label(clean == cls, structure=np.ones((3, 3)))
        for index, sl in enumerate(ndi.find_objects(labelled), 1):
            ys, xs = np.nonzero(labelled[sl] == index)
            ys, xs = ys + sl[0].start, xs + sl[1].start
            if len(xs) >= 0.3 * t_est * t_est:
                jobs.append((len(xs), cls, xs.astype(float), ys.astype(float)))
    for _, cls, xs, ys in sorted(jobs, key=lambda j: -j[0]):
        counts = [int(_in_band(xs, ys, b, 0.5 * t_est).sum()) for b in bands]
        if not counts or max(counts) < 0.6 * len(xs):
            skipped += 1
            continue
        band = bands[int(np.argmax(counts))]
        along, across = (xs, ys) if band.axis == "h" else (ys, xs)
        inside = np.abs(across - band.c) <= band.t / 2 + 0.5
        coords, occupancy = np.unique(along[inside], return_counts=True)
        coords = coords[occupancy >= 0.5 * band.t]
        if len(coords) == 0:
            skipped += 1
            continue
        a0 = max(coords.min() - 0.5, band.a0)
        a1 = min(coords.max() + 0.5, band.a1)
        if a1 - a0 < 0.5 * t_est:
            skipped += 1
            continue
        local = Band(band.axis, band.c, band.t, a0, a1).rect()
        for other in placed:
            local = local.difference(other)
        if local.is_empty or local.area < 0.5 * (a1 - a0) * band.t:
            skipped += 1
            continue
        placed.append(local)
        rects[cls].append(local)
    return rects, skipped


def _sample_grid(shape, stride):
    ys, xs = np.mgrid[0 : shape[0] : stride, 0 : shape[1] : stride]
    return xs.ravel().astype(float), ys.ravel().astype(float)


def regularize_labels(labels, uniform_thickness=False):
    """Return Regularized(shapes, report) or None when the plan should use the old path."""
    labels = np.asarray(labels, dtype=np.uint8)
    raw_band = np.isin(labels, (WALL, DOOR, WINDOW))
    if raw_band.sum() == 0:
        return None
    t_est = estimate_thickness(raw_band)
    if t_est is None or t_est < MIN_THICKNESS_PX:
        return None

    clean = clean_labels(labels, max(1.0, SMOOTH_SIGMA_REL * t_est))

    # Door/window blobs much thicker than a wall (swing arcs, mislabels) are not wall strips.
    band = clean == WALL
    for cls in (DOOR, WINDOW):
        labelled, _ = ndi.label(clean == cls, structure=np.ones((3, 3)))
        for index, sl in enumerate(ndi.find_objects(labelled), 1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if min(h, w) <= MAX_OPENING_STRIP_REL * t_est:
                band[sl] |= labelled[sl] == index

    thin = _odd(max(3, BAND_MIN_THICKNESS_REL * t_est))
    long = _odd(BAND_MIN_LENGTH_REL * t_est)
    horizontal = _open_rect(band, thin, long)
    vertical = _open_rect(band, long, thin)

    min_length = int(round(BAND_MIN_LENGTH_REL * t_est))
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
        if area >= 0.8 * h * w and 0.4 * t_est <= min(h, w) and max(h, w) <= 3 * t_est:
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
    doors = unary_union(rects[DOOR]) if rects[DOOR] else Polygon()
    windows = unary_union(rects[WINDOW]) if rects[WINDOW] else Polygon()
    walls = wall_union.difference(unary_union([doors, windows]))

    # Floor = rooms enclosed by the walls (doors/windows count as closed), kept only where
    # the model actually predicted floor. Anything else means the plan is not enclosed.
    envelope = unary_union([wall_union, doors, windows])
    holes = [
        Polygon(ring)
        for poly in (envelope.geoms if hasattr(envelope, "geoms") else [envelope])
        for ring in poly.interiors
    ]
    stride = max(1, int(min(labels.shape) // 200))
    fy, fx = np.nonzero(clean[::stride, ::stride] == FLOOR)
    fx, fy = fx.astype(float) * stride, fy.astype(float) * stride
    kept, covered = [], 0
    for hole in holes:
        inside = int(shapely.contains_xy(hole, fx, fy).sum())
        if inside * stride * stride >= 0.4 * hole.area:
            kept.append(hole)
            covered += inside
    floor_total = len(fx)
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
            "thickness_estimate_px": t_est,
            "thicknesses_px": thicknesses,
            "bands": len(bands),
            "pillars": len(pillars),
            "doors": len(rects[DOOR]),
            "windows": len(rects[WINDOW]),
            "openings_skipped": skipped,
            "wall_iou": round(iou, 4),
        },
    )
