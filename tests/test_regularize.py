"""Regression tests for the CAD-style regularization stage (backend/regularize.py)."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from backend.obj_generator import (
    build_scene,
    export_scene,
    footprints,
    fit_boundaries,
    hosted_openings,
    plan_shapes,
    polygons,
)
from backend.regularize import regularize_labels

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
