import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from shapely.geometry import Point, Polygon
from backend.app import create_app
from backend.config import Settings
from backend.jobs import Store, calibration, now
from backend.images import read_mask, Problem
from backend.maintenance import snapshot, cleanup
from backend.obj_generator import (
    build_scene,
    export_scene,
    footprints,
    host_ends,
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
        shapes = footprints(labels)
        wall_shape, opening = shapes[1], polygons(shapes[3])[0]
        self.assertTrue(host_ends(opening, wall_shape))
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
