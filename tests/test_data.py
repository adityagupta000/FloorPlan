import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from training.xml_to_mask import build
from training.confusion import evaluate
from tests.test_pipeline import SyntheticPredictor


class DatasetAudit(unittest.TestCase):
    def test_versioned_outputs_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            root = base / "dataset"
            splits = {}
            for i, split in enumerate(("train", "val", "test")):
                p = root / split
                p.mkdir(parents=True)
                Image.new("RGB", (40, 24), (i * 10, 0, 0)).save(p / "plan_scaled.png")
                (p / "model.svg").write_text(
                    f'<svg viewBox="0 0 40 24"><g class="Space"><polygon points="{i},0 39,0 39,23 0,23"/></g></svg>'
                )
                path = base / (split + ".txt")
                path.write_text(split)
                splits[split] = path
            out = base / "run"
            build(root, splits, out)
            rows = [
                json.loads(l) for l in (out / "manifest.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(sum(r["histogram"]) == 960 for r in rows))
            result = evaluate(
                out / "manifest.jsonl", "val", SyntheticPredictor(), base / "report"
            )
            self.assertEqual(result["image_count"], 1)
            splits["test"].write_text("val")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                build(root, splits, base / "bad")
            self.assertFalse((base / "bad").exists())
