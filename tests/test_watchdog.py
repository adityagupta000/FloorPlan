import multiprocessing
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from backend.config import Settings
from backend.jobs import Store, now
from backend.worker import supervise, process
from tests.test_pipeline import SyntheticPredictor


def run_supervisor():
    def shutdown(*_):
        raise SystemExit()

    signal.signal(signal.SIGTERM, shutdown)
    supervise([sys.executable, "-m", "tests.test_watchdog", "fixture"])


class Watchdog(unittest.TestCase):
    def test_stalled_attempt_replaced(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, FP_ROOT=folder, FP_DEADLINE="4"),
        ):
            store = Store(Settings.env())
            model = SyntheticPredictor()
            first, _ = store.create(Image.new("RGB", (40, 24)))
            second, _ = store.create(Image.new("RGB", (40, 24)))
            with store.connection(True) as c:
                c.execute("UPDATE jobs SET state='segment_queued'")
                c.execute("UPDATE jobs SET created=created-1 WHERE id=?", (first,))
            proc = multiprocessing.get_context("fork").Process(target=run_supervisor)
            proc.start()
            try:
                end = time.monotonic() + 30
                while time.monotonic() < end:
                    with store.connection() as c:
                        states = dict(c.execute("SELECT id,state FROM jobs"))
                    if states[second] == "review":
                        break
                    time.sleep(0.2)
                self.assertEqual(states, {first: "failed", second: "review"})
            finally:
                proc.terminate()
                proc.join(8)
                self.assertFalse(proc.is_alive())


if __name__ == "__main__" and sys.argv[1:] == ["fixture"]:
    store = Store(Settings.env())
    model = SyntheticPredictor()
    with store.connection(True) as c:
        c.execute(
            "INSERT OR REPLACE INTO worker VALUES(1,?,?)", (now(), model.identity)
        )
    row = store.claim(model.identity)
    marker = Path(os.environ["FP_ROOT"]) / "first-attempt"
    if not marker.exists():
        marker.touch()
        time.sleep(90)
    else:
        if row:
            process(store, row, model)
        time.sleep(90)
