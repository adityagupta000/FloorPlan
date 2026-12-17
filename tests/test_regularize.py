"""Regression tests for the CAD-style regularization stage (backend/regularize.py)."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from backend.obj_generator import (
    build_scene,
    export_scene,
    fit_boundaries,
    footprints,
    hosted_openings,
    plan_shapes,
    polygons,
)
from backend.regularize import regularize_labels, smooth_complex_plan

T = 12  # wall thickness of the synthetic plan, in pixels


def _vertices(shape):
    return sum(
        len(p.exterior.coords) + sum(len(i.coords) for i in p.interiors)
        for p in polygons(shape)
    )


def noisy_plan(seed=3, size=512, noise=0.25, blur=1.5):
    """Rectilinear plan with a door and a window, then wobbled like a model prediction."""
    rng = np.random.default_rng(seed)
    clean = np.zeros((size, size), np.uint8)
    clean[20:492, 20:492] = 4
    ring = np.ones_like(clean, bool)
    ring[20 + T : 492 - T, 20 + T : 492 - T] = False
    clean[ring & (clean == 4)] = 1
    clean[294:306, 20:492] = 1  # horizontal partition
    clean[20:300, 244:256] = 1  # vertical partition
    clean[294:306, 100:140] = 2  # door
    clean[20:32, 330:390] = 3  # window
    score = np.stack(
        [ndi.gaussian_filter((clean == k).astype(np.float32), 1.5) for k in range(5)]
    )
    score += rng.normal(0, noise, score.shape).astype(np.float32)
    score = ndi.gaussian_filter(score, (0, blur, blur))
    return score.argmax(0).astype(np.uint8)


@pytest.fixture(scope="module")
def labels():
    return noisy_plan()


@pytest.fixture(scope="module")
def result(labels):
    return regularize_labels(labels)


def test_regularizes_rectilinear_plan(result):
    assert result is not None
    assert len(result.report["thicknesses_px"]) == 1
    assert abs(result.report["thicknesses_px"][0] - T) <= 1.5
    assert result.report["doors"] == 1 and result.report["windows"] == 1


def test_every_wall_edge_is_axis_aligned(result):
    for cls in (1, 2, 3, 4):
        for part in polygons(result.shapes[cls]):
            for ring in (part.exterior, *part.interiors):
                c = np.asarray(ring.coords)
                dx, dy = np.abs(np.diff(c[:, 0])), np.abs(np.diff(c[:, 1]))
                assert np.all((dx < 1e-6) | (dy < 1e-6))


def test_far_fewer_vertices_than_current_pipeline(labels, result):
    old = fit_boundaries(labels, footprints(labels))
    assert _vertices(result.shapes[1]) < 0.5 * _vertices(old[1])


def test_output_does_not_depend_on_the_noise():
    shapes = [regularize_labels(noisy_plan(seed=s)).shapes for s in range(4)]
    assert len({_vertices(sh[1]) for sh in shapes}) == 1
    assert all(sh[1].symmetric_difference(shapes[0][1]).area < 1.0 for sh in shapes)


def test_openings_span_exactly_the_wall_depth(labels, result):
    thickness = result.report["thicknesses_px"][0]
    openings = hosted_openings(labels, 1)
    assert len(openings) == 2
    for opening in openings:
        assert opening["depth_px"] == pytest.approx(thickness, abs=0.02)


def test_scene_exports_and_reloads(labels):
    scene, warnings = build_scene(labels, 5.12 / 512)
    assert "unattached_opening" not in warnings
    assert export_scene(scene, "obj") and export_scene(scene, "glb")


def test_opening_ids_are_stable_between_review_and_geometry(labels):
    first = [o["opening_id"] for o in hosted_openings(labels, 1)]
    second = [o["opening_id"] for o in hosted_openings(labels, 1)]
    assert first == second and len(first) == 2


def test_diagonal_plan_falls_back_to_existing_pipeline():
    size = 512
    labels = np.full((size, size), 4, np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    labels[np.abs(xx - yy) < 8] = 1  # one long 45-degree wall
    labels[:12], labels[-12:], labels[:, :12], labels[:, -12:] = 1, 1, 1, 1
    assert regularize_labels(labels) is None
    assert set(plan_shapes(labels)) == {1, 2, 3, 4}  # old path still produces shapes


def test_escape_hatch_keeps_old_behaviour(labels):
    shapes = plan_shapes(labels, regularize=False)
    assert not getattr(shapes, "trusted_openings", False)


# --- edge cases found while stress-testing -------------------------------------------


def _noisy(clean, seed=0, noise=0.15, blur=1.2):
    rng = np.random.default_rng(seed)
    score = np.stack(
        [ndi.gaussian_filter((clean == k).astype(np.float32), 1.5) for k in range(5)]
    )
    score += rng.normal(0, noise, score.shape).astype(np.float32)
    return ndi.gaussian_filter(score, (0, blur, blur)).argmax(0).astype(np.uint8)


def _box_plan(ring=14, part=14, size=512):
    clean = np.zeros((size, size), np.uint8)
    clean[40:472, 40:472] = 4
    wall = np.ones_like(clean, bool)
    wall[40 + ring : 472 - ring, 40 + ring : 472 - ring] = False
    clean[wall & (clean == 4)] = 1
    clean[246 : 246 + part, 40:472] = 1
    clean[40:246, 300 : 300 + part] = 1
    return clean


def _build_ok(labels):
    scene, warnings = build_scene(labels, 5.12 / max(labels.shape))
    assert export_scene(scene, "obj") and export_scene(scene, "glb")
    return warnings


def test_mixed_sheet_preserves_straight_faces_of_independent_plan():
    from shapely.geometry import box
    simple = _noisy(_box_plan())
    sheet = np.hstack((simple, _complex_plan()))
    expected = plan_shapes(simple)[1]
    actual = plan_shapes(sheet)[1].intersection(box(0, 0, 511, 511))
    assert actual.equals(expected)
    for polygon in polygons(actual):
        for ring in (polygon.exterior, *polygon.interiors):
            edges = np.diff(np.asarray(ring.coords), axis=0)
            assert np.all((edges[:, 0] == 0) | (edges[:, 1] == 0))


@pytest.mark.parametrize("gap", [0, 2, 5])
def test_adjacent_openings_stay_attached_with_a_pier(gap):
    clean = _box_plan()
    clean[40:54, 100:160] = 2
    clean[40:54, 160 + gap : 220 + gap] = 3
    labels = _noisy(clean)
    openings = hosted_openings(labels, 1)
    assert len(openings) == 2  # neither opening was dropped as unattached
    assert "unattached_opening" not in _build_ok(labels)
    result = regularize_labels(labels)
    door, window = polygons(result.shapes[2])[0], polygons(result.shapes[3])[0]
    assert window.bounds[0] - door.bounds[2] >= 0.5 * 14 - 1.5  # minimum pier of wall


def test_opening_flush_against_a_perpendicular_wall_is_attached():
    clean = _box_plan()
    clean[246:260, 250:300] = 3  # ends exactly at the vertical partition
    labels = _noisy(clean)
    assert len(hosted_openings(labels, 1)) == 1
    assert "unattached_opening" not in _build_ok(labels)


def test_opening_never_cuts_into_a_perpendicular_wall():
    clean = _box_plan()
    clean[246:260, 250:316] = 3  # label runs through the T-junction
    result = regularize_labels(_noisy(clean))
    stem = result.shapes[1].intersection(result.shapes[3])
    assert stem.area < 1e-6
    window = polygons(result.shapes[3])[0]
    assert window.bounds[2] <= 300 + 1.5  # stops at the partition's face


@pytest.mark.parametrize("ring, part", [(20, 10), (10, 20)])
def test_mixed_wall_thicknesses_are_both_kept(ring, part):
    result = regularize_labels(_noisy(_box_plan(ring, part)))
    assert result is not None
    found = result.report["thicknesses_px"]
    assert len(found) == 2 and abs(found[0] - 10) <= 1.5 and abs(found[1] - 20) <= 1.5


def test_thin_walls_regularize():
    result = regularize_labels(_noisy(_box_plan(6, 6), noise=0.1, blur=1.0))
    assert result is not None
    assert abs(result.report["thicknesses_px"][0] - 6) <= 1.5


def test_a_missed_door_in_an_exterior_wall_does_not_force_the_old_path():
    clean = _box_plan()
    clean[40:54, 200:260] = 4  # model predicted floor where the door is
    result = regularize_labels(_noisy(clean))
    assert result is not None and result.report["wall_gaps_bridged_for_floor"]
    assert _build_ok(_noisy(clean)) == []


def test_open_plan_without_enclosing_walls_falls_back_safely():
    clean = _box_plan()
    clean[:, 430:] = np.where(clean[:, 430:] == 1, 4, clean[:, 430:])
    labels = _noisy(clean)
    assert regularize_labels(labels) is None
    assert set(plan_shapes(labels)) == {1, 2, 3, 4}

# Complex plans must improve without losing their non-Manhattan features.
def _complex_plan(size=512):
    clean = np.zeros((size, size), np.uint8)
    hi = size - 80
    clean[30:hi, 30:hi] = 4
    clean[30:42, 30:hi] = clean[hi-12:hi, 30:hi] = 1
    clean[30:hi, 30:42] = clean[30:hi, hi-12:hi] = 1
    for x in range(150, hi-60, 125):
        clean[30:hi, x:x+12] = 1
        for y in range(95, hi-30, 125):
            clean[y:y+30, x:x+12] = 2
    for y in range(160, hi-60, 125):
        clean[y:y+12, 30:hi] = 1
    # A diagonal partition and opening in the first room.
    yy, xx = np.mgrid[:size, :size]
    diagonal = (abs(yy-xx) <= 6) & (xx >= 55) & (xx <= 135)
    clean[diagonal] = 1
    clean[diagonal & (xx >= 85) & (xx <= 105)] = 2
    clean[30:42, 200:235] = 3
    # Exterior floor (terrace) is intentionally not an enclosed room.
    clean[hi: size-10, 45:hi-10] = 4
    # Deterministic pixel wobble along shared edges; the classes remain a partition.
    shift = np.rint(1.5 * np.sin(np.arange(size) / 5)).astype(int)
    return clean[np.clip(yy + shift[xx], 0, size-1), np.clip(xx + shift[yy], 0, size-1)]


@pytest.mark.parametrize("size", [512, 1024])
def test_complex_plans_smooth_without_losing_openings_or_topology(size):
    import shapely
    labels = _complex_plan(size)
    raw = footprints(labels)
    result = smooth_complex_plan(labels, raw)
    assert result is not None
    assert _vertices(result.shapes[1]) < 0.6 * _vertices(raw[1])
    for cls in (1, 2, 3, 4):
        before, after = raw[cls], result.shapes[cls]
        assert after.is_valid
        assert len(polygons(before)) == len(polygons(after))
        assert sum(len(p.interiors) for p in polygons(before)) == sum(len(p.interiors) for p in polygons(after))
        assert shapely.hausdorff_distance(before, after, densify=0.25) <= result.report["tolerance_px"] + 1e-6
    for cls in (2, 3):
        assert raw[cls].equals(result.shapes[cls])
    for left in range(1, 5):
        for right in range(left+1, 5):
            assert result.shapes[left].intersection(result.shapes[right]).area < 1e-6
    # Exterior floor survives instead of being discarded for not enclosing a room.
    assert result.shapes[4].intersection(shapely.box(50, size-70, 100, size-20)).area > 2000


def test_complex_path_is_used_and_diagonal_opening_remains_hosted():
    labels = _complex_plan()
    assert regularize_labels(labels) is None
    raw = footprints(labels)
    shapes = plan_shapes(labels)
    assert _vertices(shapes[1]) < 0.8 * _vertices(raw[1])
    assert shapes[2].equals(raw[2])
    before = hosted_openings(labels, 1)
    assert any(abs(o["axis"][0]) > 0.3 and abs(o["axis"][1]) > 0.3 for o in before)
    assert [o["opening_id"] for o in before] == [o["opening_id"] for o in hosted_openings(labels, 1)]
    scene, warnings = build_scene(labels, 0.01)
    assert "unattached_opening" not in warnings
    assert export_scene(scene, "glb")
    assert export_scene(scene, "obj")


def test_complex_smoothing_keeps_courtyards_and_disconnected_floor():
    labels = _complex_plan()
    labels[200:230, 200:230] = 0
    labels[470:490, 470:490] = 4
    raw = footprints(labels)
    result = smooth_complex_plan(labels, raw)
    assert result is not None
    assert len(polygons(result.shapes[4])) == len(polygons(raw[4]))
    assert sum(len(p.interiors) for p in polygons(result.shapes[4])) == sum(len(p.interiors) for p in polygons(raw[4]))


def test_complex_smoothing_declines_subpixel_walls():
    labels = np.zeros((128, 128), np.uint8)
    labels[20:22, 20:100] = 1
    assert smooth_complex_plan(labels, footprints(labels)) is None


@pytest.mark.parametrize("size", [256, 512, 1024])
def test_long_shallow_wall_steps_are_straightened(size):
    labels = np.zeros((size, size), np.uint8)
    labels[20:size-20, 20:size-20] = 4
    labels[20:32, 20:size-20] = 1
    labels[size-32:size-20, 20:size-20] = 1
    labels[20:size-20, 20:32] = 1
    labels[20:size-20, size-32:size-20] = 1
    # Long two-pixel ledges, rather than only high-frequency stair stepping.
    for x in range(45, size-45, 50):
        labels[32:34, x:min(x+25, size-40)] = 1
    raw = footprints(labels)
    result = smooth_complex_plan(labels, raw)
    assert result is not None
    assert result.report["mode"] in ("shared_edge_line_fitting", "shared_edge_axis_fitting")
    assert _vertices(result.shapes[1]) <= 12
    assert len(polygons(result.shapes[1])[0].interiors) == 1
    from backend.obj_generator import build_scene_from_shapes
    scene, _ = build_scene_from_shapes(result.shapes, 0.01)
    assert export_scene(scene, "glb") and export_scene(scene, "obj")


def test_axis_fitting_straightens_drift_without_detaching_junctions_or_diagonals():
    from shapely.geometry import LineString
    from backend.regularize import _square_near_axial_edges
    lines = [LineString([(0, 0), (2, 100), (0, 200)]),
             LineString([(2, 100), (100, 102)]),
             LineString([(100, 102), (160, 162)])]
    fitted = _square_near_axial_edges(lines, 3, 10)
    vertical, branch, diagonal = [list(line.coords) for line in fitted]
    assert len({p[0] for p in vertical}) == 1
    assert branch[0] == vertical[1]
    assert branch[0][1] == branch[1][1]
    assert diagonal[0] == branch[1]
    assert diagonal[-1] == (160, 162)
    assert abs(diagonal[-1][0] - diagonal[0][0]) > 50
    assert abs(diagonal[-1][1] - diagonal[0][1]) > 50


def test_complex_smoothing_exports_obj_with_exterior_floor():
    labels = _noisy(_box_plan())
    labels[472:505, 60:440] = 4
    result = smooth_complex_plan(labels, footprints(labels))
    assert result is not None
    from backend.obj_generator import build_scene_from_shapes
    scene, warnings = build_scene_from_shapes(result.shapes, 0.01)
    assert export_scene(scene, "obj") and export_scene(scene, "glb")


def test_overlapping_fitted_openings_are_reviewable_and_do_not_fail_geometry(monkeypatch):
    from shapely import box, unary_union
    import backend.obj_generator as generator
    first = box(20, 20, 32, 30)
    second = box(34, 20, 46, 30)
    walls = unary_union([box(10, 20, 20, 30), box(32, 20, 34, 30), box(46, 20, 56, 30)])
    shapes = {1: walls, 2: unary_union([first, second]), 3: box(0, 0, 0, 0), 4: box(10, 32, 56, 50)}
    common_face = box(20, 20, 46, 30)
    monkeypatch.setattr(generator, "host_ends", lambda opening, wall: True)
    monkeypatch.setattr(generator, "_opening_wall_face_geometry", lambda opening, wall: (common_face, np.array([1., 0.]), 12.))
    hosted = generator.hosted_openings_from_shapes(shapes, 1)
    detached = generator.detached_openings_from_shapes(shapes, 1)
    assert len(hosted) == 1
    assert len(detached) == 1
    assert hosted[0]["opening_id"] != detached[0]["opening_id"]
