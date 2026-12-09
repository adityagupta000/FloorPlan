import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from backend.config import Settings
from backend.app import create_app
from backend.images import read_mask, decode_upload, Problem
from backend.jobs import Store
from backend.worker import process
from tests.test_pipeline import SyntheticPredictor, picture


class Boundaries(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = Settings(Path(tmp.name).resolve(), free_bytes=0)

    def test_exif_and_transparency(self):
        stream = io.BytesIO()
        img = Image.new("RGB", (8, 3))
        exif = Image.Exif()
        exif[274] = 6
        img.save(stream, "JPEG", exif=exif)
        stream.seek(0)
        self.assertEqual(decode_upload(stream, "image.jpg", self.cfg).size, (3, 8))
        stream = io.BytesIO()
        Image.new("RGBA", (3, 3), (0, 0, 0, 0)).save(stream, "PNG")
        stream.seek(0)
        self.assertEqual(
            decode_upload(stream, "image.png", self.cfg).getpixel((0, 0)),
            (255, 255, 255),
        )

    def test_image_caps_and_wrong_mask_codec(self):
        tiny = Settings(self.cfg.root, pixels=100, free_bytes=0)
        with self.assertRaises(Problem) as ex:
            decode_upload(picture(), "foo.png", tiny)
        self.assertEqual(ex.exception.status, 413)
        for fmt, mode in (("JPEG", "L"), ("PNG", "RGB"), ("PNG", "I;16")):
            with self.subTest(mode=mode):
                buf = io.BytesIO()
                Image.new(mode, (10, 10)).save(buf, fmt)
                buf.seek(0)
                with self.assertRaises(Problem):
                    read_mask(buf)
        buf = io.BytesIO()
        Image.new("L", (2, 2), 8).save(buf, "PNG")
        buf.seek(0)
        with self.assertRaises(Problem):
            read_mask(buf)

    def test_publication_failure(self):
        store = Store(self.cfg)
        image = Image.new("RGB", (40, 24))
        job, token = store.create(image)
        with store.connection(True) as c:
            c.execute("UPDATE jobs SET state='segment_queued' WHERE id=?", (job,))
        row = store.claim("fixture")
        with patch.object(
            store, "register", side_effect=OSError("injected staging fault")
        ):
            process(store, row, SyntheticPredictor())
        with store.connection() as c:
            self.assertEqual(store.owner(c, job, token)["state"], "failed")
            self.assertEqual(
                [r[0] for r in c.execute("SELECT kind FROM artifacts")], ["source"]
            )

    def test_rate_and_storage_cap(self):
        client = create_app(
            Settings(self.cfg.root, per_hour=1, free_bytes=0)
        ).test_client()
        for expected in (201, 429):
            self.assertEqual(
                client.post(
                    "/api/v1/jobs", data={"image": (picture(), "same.png")}
                ).status_code,
                expected,
            )
        client = create_app(Settings(self.cfg.root, free_bytes=10**18)).test_client()
        self.assertEqual(
            client.post(
                "/api/v1/jobs", data={"image": (picture(), "same.png")}
            ).status_code,
            503,
        )
