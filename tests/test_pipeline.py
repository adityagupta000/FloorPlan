import io
import tempfile
import unittest
import trimesh
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import transform as transform_geometry, unary_union
from backend.app import create_app
from backend.config import Settings
from backend.jobs import Store, calibration, now
from backend.images import read_mask, Problem
from backend.maintenance import snapshot, cleanup
from backend.obj_generator import (
    build_scene,
    export_scene,
    fit_boundaries,
    footprints,
    host_ends,
    opening_to_wall_faces,
    polygons,
)
from backend.preprocessing import prepare, restore
from backend.worker import process
from training.metrics import counts, report


class SyntheticPredictor:
    identity = "synthetic-test-only"

    def predict(self, image):
        a = np.full((image.height, image.width), 4, np.uint8)
        a[2:5] = 1
        a[2:5, 6:13] = 2
        a[2:5, 17:24] = 3
        a[8:11, 7:10] = 0
        return a


def picture(fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (40, 24), "white").save(buf, fmt)
    buf.seek(0)
    return buf


def opening_plan_dimensions(opening, scale):
    coords = np.asarray(opening.minimum_rotated_rectangle.exterior.coords[:4])
    sides = np.roll(coords, -1, axis=0) - coords
    lengths = np.linalg.norm(sides, axis=1)
    long = sides[np.argmax(lengths)]
    axis = long / np.linalg.norm(long)
    perpendicular = np.array([-axis[1], axis[0]])
    points = np.asarray(opening.boundary.coords)
    along = points @ axis
    across = points @ perpendicular
    return (along.max() - along.min()) * scale, (
        across.max() - across.min()
    ) * scale


def imported_floor_wall_seam_mismatch(data, fmt, expected_seam, scale):
    imported = trimesh.load(
        io.BytesIO(data), file_type=fmt, force="scene", process=False
    )
    floor_triangles = []
    wall_triangles = []
    for mesh in imported.geometry.values():
        faces = np.asarray(mesh.faces)
        vertices = np.asarray(mesh.vertices)
        colors = np.asarray(mesh.visual.face_colors)
        triangles = vertices[faces]
        at_floor = np.all(np.isclose(triangles[:, :, 1], 0.0, atol=1e-6), axis=1)
        is_floor = np.all(colors[:, :3] == [220, 198, 158], axis=1)
        is_wall = np.all(colors[:, :3] == [112, 117, 120], axis=1)
        floor_triangles.extend(triangles[at_floor & is_floor])
        wall_triangles.extend(triangles[at_floor & is_wall])
    floor_cap = unary_union(
        [Polygon(triangle[:, [0, 2]]) for triangle in floor_triangles]
    )
    wall_cap = unary_union(
        [Polygon(triangle[:, [0, 2]]) for triangle in wall_triangles]
    )
    actual_seam = floor_cap.boundary.intersection(wall_cap.boundary)
    expected_world = transform_geometry(
        lambda x, y, z=None: (np.asarray(x) * scale, np.asarray(y) * scale),
        expected_seam,
    )
    if expected_world.is_empty or actual_seam.is_empty:
        return float("inf")
    return expected_world.hausdorff_distance(actual_seam)


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = Settings(self.root / "live", free_bytes=0)
        self.store = Store(self.cfg)
        self.client = create_app(self.cfg).test_client()
        self.predictor = SyntheticPredictor()

    def upload(self, fmt="PNG"):
        res = self.client.post(
            "/api/v1/jobs", data={"image": (picture(fmt), "floor." + fmt.lower())}
        )
        self.assertEqual(res.status_code, 201, res.json)
        return "/api/v1/jobs/" + res.json["job_id"], {
            "Authorization": "Bearer " + res.json["access_token"]
        }

    def segment(self):
        url, h = self.upload("JPEG")
        for _ in range(2):
            self.assertEqual(
                self.client.post(url + "/segment", headers=h, json={}).status_code, 202
            )
        row = self.store.claim(self.predictor.identity)
        process(self.store, row, self.predictor)
        return url, h

    def test_end_to_end(self):
        url, h = self.segment()
        raw = self.client.get(url + "/artifacts/labels", headers=h)
        self.addCleanup(raw.close)
        self.assertTrue(
            np.array_equal(
                read_mask(io.BytesIO(raw.data)),
                self.predictor.predict(Image.new("L", (40, 24))),
            )
        )
        self.assertEqual(
            self.client.put(
                url + "/mask",
                headers={**h, "If-Match": "0"},
                data=raw.data,
                content_type="image/png",
            ).status_code,
            409,
        )
        edited = self.client.put(
            url + "/mask",
            headers={**h, "If-Match": "1"},
            data=raw.data,
            content_type="image/png",
        )
        self.assertEqual(edited.json["mask_revision"], 2)
        cmd = dict(
            review_confirmed=True,
            mask_revision=2,
            calibration=dict(a=[0, 0], b=[20, 0], distance=4, unit="m"),
        )
        for _ in range(2):
            self.assertEqual(
                self.client.post(url + "/geometry", headers=h, json=cmd).status_code,
                202,
            )
        process(self.store, self.store.claim(self.predictor.identity), self.predictor)
        self.assertEqual(
            self.client.post(url + "/geometry", headers=h, json=cmd).status_code, 200
        )
        with self.client.get(url + "/artifacts/glb", headers=h) as mesh:
            self.assertEqual(mesh.data[:4], b"glTF")
        with self.client.get(url + "/artifacts/obj", headers=h) as mesh:
            self.assertIn(b"v ", mesh.data)
        self.assertEqual(
            self.client.get(url, headers=h).json["scale_mode"], "calibrated"
        )

    def test_owner_and_names(self):
        a, first = self.upload()
        b, other = self.upload()
        self.assertNotEqual(a, b)
        for cred in ({}, other):
            for suffix in ("", "/artifacts/source", "/artifacts/glb"):
                self.assertEqual(
                    self.client.get(a + suffix, headers=cred).status_code, 404
                )
            for stage in ("segment", "geometry"):
                self.assertEqual(
                    self.client.post(
                        a + "/" + stage, headers=cred, json={}
                    ).status_code,
                    404,
                )
            self.assertEqual(
                self.client.put(a + "/mask", headers=cred).status_code, 404
            )
        self.assertEqual(
            self.client.get(a + "/artifacts/glb", headers=first).status_code, 409
        )
        self.assertEqual(self.client.get("/api/download/test.obj").status_code, 404)

    def test_unsupported_input(self):
        for data, name, code in (
            (picture("JPEG"), "plan.png", 415),
            (io.BytesIO(b""), "plan.jpg", 422),
            (picture(), "plan.pdf", 415),
        ):
            self.assertEqual(
                self.client.post(
                    "/api/v1/jobs", data={"image": (data, name)}
                ).status_code,
                code,
            )
        self.assertEqual(self.client.post("/api/v1/jobs", data={}).status_code, 400)
        with self.store.connection() as c:
            self.assertEqual(c.execute("select count(*) from jobs").fetchone()[0], 0)

    def test_race_and_stale_publication(self):
        url, h = self.upload()
        self.client.post(url + "/segment", headers=h, json={})
        with ThreadPoolExecutor(2) as pool:
            claims = list(pool.map(self.store.claim, ["model", "model"]))
        self.assertEqual(sum(x is not None for x in claims), 1)
        row = next(x for x in claims if x)
        with self.store.connection(True) as c:
            c.execute("update jobs set attempt='other'")
        process(self.store, row, self.predictor)
        self.assertEqual(
            self.client.get(url + "/artifacts/preview", headers=h).status_code, 409
        )

    def test_restore_and_expiry(self):
        url, h = self.segment()
        backup = self.root / "backup"
        restored = self.root / "restore"
        self.assertEqual(snapshot(self.store, backup)["verified_artifacts"], 3)
        snapshot(Store(Settings(backup)), restored, True)
        client = create_app(Settings(restored)).test_client()
        self.assertEqual(client.get(url, headers=h).json["state"], "review")
        with (
            patch("backend.jobs.now", return_value=now() + 90000),
            patch("backend.maintenance.now", return_value=now() + 90000),
        ):
            self.assertEqual(self.client.get(url, headers=h).status_code, 410)
            self.assertEqual(cleanup(self.store)["removed"], 0)
            self.assertEqual(cleanup(self.store, True)["removed"], 1)
            self.assertEqual(cleanup(self.store, True)["removed"], 0)

    def test_health_and_commands(self):
        self.assertEqual(self.client.get("/api/v1/health/live").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/health/ready").status_code, 503)
        url, h = self.upload()
        self.assertEqual(
            self.client.post(
                url + "/segment", headers=h, json={"filename": "other"}
            ).status_code,
            400,
        )

    def test_geometry(self):
        x = self.predictor.predict(Image.new("L", (40, 24)))
        shapes = footprints(x)
        self.assertEqual(shapes[4].area, int((x == 4).sum()))
        self.assertTrue(any(len(p.interiors) for p in shapes[4].geoms))
        scene, warnings = build_scene(x, 0.1)
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(scene.extents[0], 4)
        self.assertAlmostEqual(scene.extents[1], 2.53)
        self.assertAlmostEqual(scene.extents[2], 2.4)
        self.assertTrue(export_scene(scene, "glb").startswith(b"glTF"))
        with self.assertRaises(Problem):
            build_scene(np.zeros_like(x), 0.1)

    def test_stair_stepped_window_lintel_keeps_opening(self):
        labels = np.full((36, 36), 4, np.uint8)
        labels[3:33, 3:33] = 1
        offsets = [0, 0, 1, 1, 0, 0, -1, -1] * 3
        for y in range(8, 28):
            offset = offsets[(y - 8) % len(offsets)]
            labels[y, 13 + offset:19 + offset] = 3

        scale = 0.1
        shapes = fit_boundaries(labels)
        wall_shape, opening = shapes[1], polygons(shapes[3])[0]
        self.assertTrue(host_ends(opening, wall_shape))
        self.assertAlmostEqual(opening.area, 120.0, places=8)
        scene, warnings = build_scene(labels, scale)
        self.assertEqual(warnings, [])

        meshes = list(scene.geometry.items())
        wall_meshes = [mesh for name, mesh in meshes if name.startswith("wall_")]
        base_wall = next(
            mesh for mesh in wall_meshes if abs(mesh.extents[1] - 2.5) < 1e-8
        )
        opening_center = np.asarray(opening.centroid.coords[0]) * scale
        for height in (0, 2.5):
            cap_faces = []
            for face in base_wall.faces:
                triangle = base_wall.vertices[face]
                if np.allclose(triangle[:, 1], height):
                    cap_faces.append(Polygon(triangle[:, [0, 2]]))
            self.assertFalse(
                any(
                    triangle.area > 0
                    and triangle.covers(Point(*opening_center))
                    for triangle in cap_faces
                )
            )

        windows = [mesh for name, mesh in meshes if name.startswith("window_")]
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(abs(mesh.extents[1] - 0.035) < 1e-8 for mesh in windows))
        self.assertTrue(
            all(
                np.isfinite(mesh.vertices).all() and mesh.nondegenerate_faces().all()
                for _, mesh in meshes
            )
        )

    def test_supported_notch_is_fitted_and_intentional_offset_survives(self):
        notch = np.full((40, 40), 4, np.uint8)
        notch[4:36, 12:15] = 1
        notch[19, 12] = 4
        original_notch = footprints(notch)[1]
        fitted_notch = fit_boundaries(notch)[1]
        expected_straight_wall = box(11.5, 3.5, 14.5, 35.5)
        self.assertEqual(fitted_notch.symmetric_difference(expected_straight_wall).area, 0)
        self.assertAlmostEqual(original_notch.hausdorff_distance(fitted_notch), 1.0)
        self.assertAlmostEqual(original_notch.area, 95.0)
        self.assertAlmostEqual(fitted_notch.area, 96.0)

        offset = np.full((40, 40), 4, np.uint8)
        offset[4:20, 12:15] = 1
        offset[20, 12:18] = 1
        offset[21:36, 15:18] = 1
        original_offset = footprints(offset)[1]
        fitted_offset = fit_boundaries(offset)[1]
        expected_offset = unary_union(
            [
                box(11.5, 3.5, 14.5, 19.5),
                box(11.5, 19.5, 17.5, 20.5),
                box(14.5, 20.5, 17.5, 35.5),
            ]
        )
        self.assertTrue(fitted_offset.equals(expected_offset))
        self.assertTrue(fitted_offset.equals(original_offset))
        print(
            "FIT notch: expected wall rectangle 3x32 px,",
            "before_area_px2=95 after_area_px2=96 max_displacement_px=1.0",
            "before_vertices=11 after_vertices=5",
        )
        print(
            "FIT intentional offset: exact step at rows 19.5..20.5 px retained,",
            "before_after_symmetric_difference_px2=",
            original_offset.symmetric_difference(fitted_offset).area,
        )

    def test_local_fit_keeps_safe_tiles_when_one_candidate_is_rejected(self):
        labels = np.full((128, 256), 4, np.uint8)
        labels[10:16, 4:60] = 1
        labels[10:16, 16:24] = 3
        labels[10:16, 40:48] = 2
        labels[10, 31] = 4

        labels[10:16, 68:124] = 1
        labels[10, 90] = 4

        labels[:, 160] = 1
        labels[20:28, 144:152] = 0

        labels[6:58, 220:226] = 1
        labels[32, 218:220] = 1

        original = footprints(labels)
        fitted = fit_boundaries(labels, original)

        def vertex_count(shape):
            return sum(
                len(part.exterior.coords) - 1
                + sum(len(ring.coords) - 1 for ring in part.interiors)
                for part in polygons(shape)
            )
        first_tile = box(-0.5, -0.5, 63.5, 63.5)
        second_tile = box(63.5, -0.5, 127.5, 63.5)
        rejected_tile = box(191.5, -0.5, 255.5, 63.5)

        self.assertGreater(
            original[1].intersection(first_tile).symmetric_difference(
                fitted[1].intersection(first_tile)
            ).area,
            0,
        )
        self.assertEqual(
            fitted[1].intersection(second_tile).area,
            box(67.5, 9.5, 123.5, 15.5).area,
        )
        self.assertTrue(
            fitted[1].intersection(rejected_tile).equals(
                original[1].intersection(rejected_tile)
            )
        )

        door = polygons(fitted[2])[0]
        window = polygons(fitted[3])[0]
        self.assertTrue(host_ends(door, fitted[1]))
        self.assertTrue(host_ends(window, fitted[1]))
        self.assertEqual(opening_plan_dimensions(door, 1.0), (8.0, 6.0))
        self.assertEqual(opening_plan_dimensions(window, 1.0), (8.0, 6.0))
        self.assertEqual(len(polygons(fitted[4])), 2)
        self.assertTrue(any(part.interiors for part in polygons(fitted[4])))
        self.assertLess(vertex_count(fitted[1]), vertex_count(original[1]))
        self.assertLess(vertex_count(fitted[4]), vertex_count(original[4]))

        scene, warnings = build_scene(labels, 0.05)
        self.assertNotIn("unattached_opening", warnings)
        self.assertTrue(
            all(mesh.is_watertight for mesh in scene.geometry.values())
        )

    def test_analytic_wall_rasters_measure_fitting_error(self):
        max_angle_error = 0.0
        max_length_error = 0.0
        max_centerline_shift = 0.0
        max_boundary_displacement = 0.0
        max_relative_thickness_error = 0.0

        for angle in (0, 26.565, 45, 63.435, 90):
            radians = np.radians(angle)
            direction = np.array([np.cos(radians), np.sin(radians)])
            normal = np.array([-direction[1], direction[0]])
            for thickness, offset in ((2.5, 0.15), (4.0, 0.35), (6.0, 0.6)):
                with self.subTest(
                    angle=angle, thickness=thickness, offset=offset
                ):
                    start = np.array([24.15 + offset, 28.35 - offset])
                    length = 78.0
                    yy, xx = np.mgrid[0:128, 0:128]
                    relative = np.stack((xx, yy), axis=-1) - start
                    along = relative @ direction
                    across = relative @ normal
                    labels = np.zeros((128, 128), np.uint8)
                    labels[
                        (along >= 0)
                        & (along <= length)
                        & (np.abs(across) <= thickness / 2)
                    ] = 1

                    raw = footprints(labels)[1]
                    fitted = fit_boundaries(labels)[1]
                    self.assertEqual(len(polygons(fitted)), 1)
                    rectangle = np.asarray(
                        fitted.minimum_rotated_rectangle.exterior.coords[:4]
                    )
                    sides = np.roll(rectangle, -1, axis=0) - rectangle
                    side_lengths = np.linalg.norm(sides, axis=1)
                    long_index = int(np.argmax(side_lengths))
                    fitted_direction = sides[long_index] / side_lengths[long_index]
                    fitted_angle = abs(
                        np.degrees(
                            np.arctan2(
                                fitted_direction[1], fitted_direction[0]
                            )
                        )
                    ) % 180
                    fitted_angle = min(fitted_angle, 180 - fitted_angle)
                    angle_error = abs(fitted_angle - angle)
                    length_error = abs(side_lengths[long_index] - length)
                    fitted_thickness = side_lengths[1 - long_index]
                    centerline_shift = abs(
                        (
                            np.asarray(fitted.centroid.coords[0])
                            - start
                            - length / 2 * direction
                        )
                        @ normal
                    )
                    boundary_displacement = raw.hausdorff_distance(fitted)
                    relative_thickness_error = (
                        abs(fitted_thickness - thickness) / thickness
                    )

                    max_angle_error = max(max_angle_error, angle_error)
                    max_length_error = max(max_length_error, length_error)
                    max_centerline_shift = max(
                        max_centerline_shift, centerline_shift
                    )
                    max_boundary_displacement = max(
                        max_boundary_displacement, boundary_displacement
                    )
                    max_relative_thickness_error = max(
                        max_relative_thickness_error,
                        relative_thickness_error,
                    )
                    self.assertAlmostEqual(raw.area, fitted.area, places=7)
                    self.assertLessEqual(angle_error, 2.0)
                    self.assertLessEqual(length_error, 2.0)
                    self.assertLessEqual(centerline_shift, 1.0)
                    self.assertLessEqual(boundary_displacement, 1.0 + 1e-8)

        print(
            "ANALYTIC wall raster maxima:",
            f"angle_error_deg={max_angle_error:.3f}",
            f"along_length_error_px={max_length_error:.3f}",
            f"centerline_shift_px={max_centerline_shift:.3f}",
            f"boundary_displacement_px={max_boundary_displacement:.3f}",
            f"relative_thickness_error={max_relative_thickness_error:.3f}",
        )

    def test_diagonal_wall_fit_and_thin_partition_adjacency(self):
        labels = np.zeros((48, 48), np.uint8)
        for x in range(6, 42):
            y = 7 + x // 2
            labels[y - 1:y + 2, x] = 1

        def dimensions(shape, scale):
            corners = np.asarray(shape.minimum_rotated_rectangle.exterior.coords[:4])
            sides = np.roll(corners, -1, axis=0) - corners
            lengths = np.linalg.norm(sides, axis=1)
            long_index = int(np.argmax(lengths))
            direction = sides[long_index] / lengths[long_index]
            angle = np.degrees(np.arctan2(direction[1], direction[0]))
            if angle < 0:
                angle += 180
            return (
                angle,
                float(lengths[long_index] * scale),
                float(lengths[1 - long_index] * scale),
            )

        original_diagonal = footprints(labels)[1]
        fitted_diagonal = fit_boundaries(labels)[1]
        scale = 0.05
        angle, length, thickness = dimensions(fitted_diagonal, scale)
        before_angle, _, before_thickness = dimensions(original_diagonal, scale)
        # The fixture's three-pixel vertical band projects onto the wall normal.
        expected_thickness = 3.0 * scale * np.cos(np.arctan(0.5))
        scene, warnings = build_scene(labels, 0.05)
        wall_meshes = [
            mesh for name, mesh in scene.geometry.items()
            if name.startswith("wall_")
        ]
        self.assertEqual(warnings, ["floor_missing"])
        self.assertLess(abs(angle - np.degrees(np.arctan(0.5))), 1.5)
        self.assertLess(abs(before_angle - angle), 1.5)
        self.assertLess(abs(thickness - expected_thickness), scale * 0.05)
        self.assertLess(
            abs(thickness - expected_thickness),
            abs(before_thickness - expected_thickness),
        )
        self.assertLess(abs(length - 2.05), 0.05)
        self.assertLessEqual(original_diagonal.hausdorff_distance(fitted_diagonal), 1.0)
        self.assertTrue(all(np.isfinite(mesh.vertices).all() for mesh in wall_meshes))
        self.assertTrue(all(mesh.nondegenerate_faces().all() for mesh in wall_meshes))

        partition = np.zeros((40, 40), np.uint8)
        partition[5:35, 5:17] = 4
        partition[5:35, 17] = 1
        partition[5:35, 18:30] = 4
        before_partition = footprints(partition)
        after_partition = fit_boundaries(partition)
        self.assertEqual(len(polygons(before_partition[4])), 2)
        self.assertEqual(len(polygons(after_partition[4])), 2)
        self.assertTrue(before_partition[1].equals(after_partition[1]))
        self.assertAlmostEqual(
            min(opening_plan_dimensions(part, 1.0)[1] for part in polygons(after_partition[1])),
            1.0,
        )
        print(
            "FIT diagonal: before_angle_deg=", round(before_angle, 3),
            "after_angle_deg=", round(angle, 3),
            "along_length_m=", round(length, 4),
            "intended_perpendicular_thickness_m=", round(expected_thickness, 4),
            "before_perpendicular_thickness_m=", round(before_thickness, 4),
            "perpendicular_thickness_m=", round(thickness, 4),
            "fitted_thickness_error_px=",
            round(abs(thickness - expected_thickness) / scale, 4),
            "before_vertices=", len(polygons(original_diagonal)[0].exterior.coords),
            "after_vertices=", len(polygons(fitted_diagonal)[0].exterior.coords),
        )
        print(
            "FIT thin partition: thickness_px=1 floor_components_before_after=2_2"
        )

    def test_courtyard_hole_and_valid_openings_baseline(self):
        labels = np.zeros((40, 40), np.uint8)
        labels[5:35, 5:35] = 4
        labels[16:24, 16:24] = 0

        floor_shape = fit_boundaries(labels)[4]
        scene, warnings = build_scene(labels, 0.05)
        self.assertEqual(warnings, [])
        self.assertTrue(any(len(poly.interiors) for poly in polygons(floor_shape)))
        floor_meshes = [
            mesh for name, mesh in scene.geometry.items()
            if name.startswith("floor_")
        ]
        courtyard_vertices = sum(len(mesh.vertices) for mesh in floor_meshes)
        courtyard_faces = sum(len(mesh.faces) for mesh in floor_meshes)
        print(
            "BASELINE courtyard:",
            "hole_count=",
            sum(len(poly.interiors) for poly in polygons(floor_shape)),
            "floor_vertices=", courtyard_vertices,
            "floor_faces=", courtyard_faces,
        )

        openings = np.zeros((40, 40), np.uint8)
        openings[:, :] = 4
        openings[5:35, 20] = 1
        openings[14:19, 20] = 3
        openings[26:31, 20] = 2
        original_openings = footprints(openings)
        shapes = fit_boundaries(openings, original_openings)
        window = polygons(shapes[3])[0]
        door = polygons(shapes[2])[0]
        original_window = polygons(original_openings[3])[0]
        original_door = polygons(original_openings[2])[0]
        self.assertTrue(host_ends(window, shapes[1]))
        self.assertTrue(host_ends(door, shapes[1]))
        window_length, window_thickness = opening_plan_dimensions(window, 0.05)
        door_length, door_thickness = opening_plan_dimensions(door, 0.05)
        original_window_length, _ = opening_plan_dimensions(original_window, 0.05)
        original_door_length, _ = opening_plan_dimensions(original_door, 0.05)
        opening_scene, opening_warnings = build_scene(openings, 0.05)
        self.assertEqual(opening_warnings, [])
        print(
            "BASELINE valid-openings:",
            "window_width_m=", window_length,
            "window_wall_thickness_m=", window_thickness,
            "door_width_m=", door_length,
            "door_wall_thickness_m=", door_thickness,
            "default_wall_height_m=2.5",
            "default_sill_height_m=0.85",
            "default_window_top_m=2.05",
        )
        self.assertAlmostEqual(window_length, 0.25, places=8)
        self.assertAlmostEqual(door_length, 0.25, places=8)
        self.assertLessEqual(abs(window_length - original_window_length), 0.05)
        self.assertLessEqual(abs(door_length - original_door_length), 0.05)
        self.assertLessEqual(window_thickness, 0.05)
        self.assertLessEqual(door_thickness, 0.05)

        detached = np.copy(openings)
        detached[32:35, 8:11] = 2
        detached_scene, detached_warnings = build_scene(detached, 0.05)
        self.assertIn("unattached_opening", detached_warnings)
        print(
            "BASELINE detached-door:",
            "warning=", detached_warnings,
            "valid_meshes=", all(
                np.isfinite(mesh.vertices).all()
                and mesh.nondegenerate_faces().all()
                for mesh in detached_scene.geometry.values()
            ),
        )

        seam_labels = np.zeros((40, 40), np.uint8)
        seam_labels[5:35, 5:35] = 4
        seam_labels[5, 5:35] = 1
        seam_shapes = fit_boundaries(seam_labels)
        seam_scene, seam_warnings = build_scene(seam_labels, 0.05)
        self.assertEqual(seam_warnings, [])
        expected_seam = seam_shapes[4].boundary.intersection(
            seam_shapes[1].boundary
        )
        for fmt in ("glb", "obj"):
            mismatch = imported_floor_wall_seam_mismatch(
                export_scene(seam_scene, fmt), fmt, expected_seam, 0.05
            )
            print(
                "FIT 0.1mm seam:",
                f"format={fmt}",
                "worst_shared_floor_wall_mismatch_m=", mismatch,
                "obj_unit_convention=m (model-space meters)",
            )
            self.assertLessEqual(mismatch, 0.0001)

    def test_irregular_floor_hole_extrusion_is_watertight(self):
        labels = np.zeros((120, 140), np.uint8)
        labels[10:110, 10:130] = 4
        for x in range(15, 125, 5):
            labels[10:12, x] = 0
        for y in range(15, 105, 5):
            labels[y:y + 2, 128:130] = 0
        labels[50:59, 60:69] = 0

        floor_shape = fit_boundaries(labels)[4]
        self.assertTrue(any(part.interiors for part in polygons(floor_shape)))
        scene, warnings = build_scene(labels, 0.05)
        floor_meshes = [
            mesh for name, mesh in scene.geometry.items()
            if name.startswith("floor_")
        ]
        self.assertEqual(warnings, [])
        self.assertTrue(floor_meshes)
        self.assertTrue(all(mesh.is_watertight for mesh in floor_meshes))
        self.assertAlmostEqual(
            sum(mesh.volume for mesh in floor_meshes),
            floor_shape.area * 0.05**2 * 0.03,
            places=6,
        )

    def test_openings_fit_both_wall_faces_in_glb_and_obj(self):
        labels = np.full((40, 52), 4, np.uint8)
        labels[14:24, 4:48] = 1
        labels[17:21, 12:20] = 3
        fixtures = [("off-center thick wall", labels, np.array([1.0, 0.0]), 10.0)]

        labels = np.full((40, 52), 4, np.uint8)
        labels[15:18, 4:48] = 1
        labels[16, 24:31] = 2
        fixtures.append(("thin partition", labels, np.array([1.0, 0.0]), 3.0))

        labels = np.full((40, 52), 4, np.uint8)
        labels[18:34, 8:46] = 1
        labels[5:21, 20:24] = 1
        labels[20:32, 20:36] = 2
        fixtures.append(("T-junction door", labels, np.array([1.0, 0.0]), 16.0))

        axis = np.array([2.0, 1.0])
        axis /= np.linalg.norm(axis)
        normal = np.array([-axis[1], axis[0]])
        start, end = np.array([9.0, 10.0]), np.array([49.0, 30.0])
        wall = Polygon(
            [
                start + normal * 5,
                end + normal * 5,
                end - normal * 5,
                start - normal * 5,
            ]
        )
        opening_start = start + axis * (0.42 * np.linalg.norm(end - start)) + normal * 1.2
        opening_end = opening_start + axis * 9
        window = Polygon(
            [
                opening_start + normal * 1.5,
                opening_end + normal * 1.5,
                opening_end - normal * 1.5,
                opening_start - normal * 1.5,
            ]
        )
        labels = np.full((44, 60), 4, np.uint8)
        for y in range(labels.shape[0]):
            for x in range(labels.shape[1]):
                point = Point(x, y)
                if wall.covers(point):
                    labels[y, x] = 1
                if window.covers(point):
                    labels[y, x] = 3
        fixtures.append(("diagonal window", labels, axis, 10.0))

        for name, labels, expected_axis, expected_thickness in fixtures:
            with self.subTest(fixture=name):
                shapes = fit_boundaries(labels, footprints(labels))
                opening_class = 2 if name in ("thin partition", "T-junction door") else 3
                opening = polygons(shapes[opening_class])[0]
                self.assertTrue(host_ends(opening, shapes[1]))
                fitted = opening_to_wall_faces(opening, shapes[1])
                wall_rectangle = np.asarray(
                    shapes[1].minimum_rotated_rectangle.exterior.coords[:4]
                )
                wall_sides = np.roll(wall_rectangle, -1, axis=0) - wall_rectangle
                host_axis = wall_sides[
                    np.argmax(np.linalg.norm(wall_sides, axis=1))
                ]
                host_axis /= np.linalg.norm(host_axis)
                self.assertGreaterEqual(abs(np.dot(host_axis, expected_axis)), 0.96)
                expected_normal = np.array([-host_axis[1], host_axis[0]])
                span = lambda shape, direction: np.ptp(
                    np.asarray(shape.exterior.coords) @ direction
                )
                self.assertAlmostEqual(
                    span(fitted, host_axis),
                    span(opening, host_axis),
                    delta=0.25,
                )
                self.assertAlmostEqual(
                    span(fitted, expected_normal),
                    expected_thickness,
                    delta=0.75,
                )

                def to_local(x, y, z=None):
                    x, y = np.asarray(x), np.asarray(y)
                    return (
                        x * host_axis[0] + y * host_axis[1],
                        -x * host_axis[1] + y * host_axis[0],
                    )

                local_opening = transform_geometry(to_local, opening)
                local_walls = transform_geometry(to_local, shapes[1])
                local_fitted = transform_geometry(to_local, fitted)
                u0, v0, u1, v1 = local_opening.bounds
                wall_bounds = local_walls.bounds
                for u in (u0, u1):
                    section = local_walls.intersection(
                        LineString(
                            [
                                (u, wall_bounds[1] - 1),
                                (u, wall_bounds[3] + 1),
                            ]
                        )
                    )
                    parts = [
                        section,
                        *getattr(section, "geoms", ()),
                    ]
                    intervals = []
                    for part in parts:
                        if part.geom_type not in ("LineString", "LinearRing"):
                            continue
                        values = np.asarray(part.coords)[:, 1]
                        low, high = float(values.min()), float(values.max())
                        if high >= v0 - 1e-8 and low <= v1 + 1e-8:
                            intervals.append((low, high))
                    self.assertTrue(intervals, f"{name}: no host faces at u={u}")
                    expected_faces = (
                        min(low for low, _ in intervals),
                        max(high for _, high in intervals),
                    )
                    points = np.asarray(local_fitted.exterior.coords[:-1])
                    end_points = points[np.isclose(points[:, 0], u, atol=1e-7)]
                    self.assertEqual(len(end_points), 2)
                    self.assertAlmostEqual(end_points[:, 1].min(), expected_faces[0], places=7)
                    self.assertAlmostEqual(end_points[:, 1].max(), expected_faces[1], places=7)

                scene, warnings = build_scene(labels, 0.05)
                self.assertNotIn("unattached_opening", warnings)
                if opening_class == 3:
                    window_meshes = [
                        mesh for name, mesh in scene.geometry.items()
                        if name.startswith("window_")
                    ]
                    self.assertAlmostEqual(
                        min(mesh.bounds[0, 1] for mesh in window_meshes),
                        0.85,
                    )
                    self.assertAlmostEqual(
                        max(mesh.bounds[1, 1] for mesh in window_meshes),
                        2.05,
                    )

                expected_corners = np.asarray(fitted.exterior.coords[:-1]) * 0.05
                for fmt in ("glb", "obj"):
                    imported = trimesh.load(
                        io.BytesIO(export_scene(scene, fmt)),
                        file_type=fmt,
                        force="scene",
                        process=False,
                    )
                    imported_meshes = list(imported.geometry.values())
                    self.assertTrue(
                        all(
                            mesh.nondegenerate_faces().all()
                            and np.isfinite(mesh.vertices).all()
                            for mesh in imported_meshes
                        )
                    )
                    vertices = np.vstack([mesh.vertices for mesh in imported_meshes])
                    for level in (2.05, 2.5):
                        level_vertices = vertices[
                            np.isclose(vertices[:, 1], level, atol=1e-5)
                        ][:, (0, 2)]
                        for corner in expected_corners:
                            mismatch = np.linalg.norm(level_vertices - corner, axis=1).min()
                            self.assertLessEqual(mismatch, 0.0001)

    def test_metrics_transforms_scale(self):
        m = counts(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]))
        metrics = report(m)
        self.assertEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["classes"][1]["f1"], 2 / 3)
        self.assertIsNone(metrics["classes"][3]["iou"])
        image = Image.new("RGB", (31, 57))
        _, t = prepare(image, "fit")
        self.assertEqual(restore(Image.new("L", (512, 512), 3), t).size, image.size)
        self.assertAlmostEqual(
            calibration(dict(a=[20, 40], b=[220, 40], unit="m", distance=4), 240, 100),
            0.02,
        )
        with self.assertRaises(Problem):
            calibration(dict(a=[1, 1], b=[1, 1], unit="m", distance=2), 40, 40)
