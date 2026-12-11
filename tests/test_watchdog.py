from contextlib import contextmanager
import multiprocessing
import os
import signal
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from backend.config import Settings
from backend.jobs import Store, now
from backend.worker import clear_worker_row, process, reset_worker_state, supervise
from tests.test_pipeline import SyntheticPredictor


def run_supervisor():
    def shutdown(*_):
        raise SystemExit()

    signal.signal(signal.SIGTERM, shutdown)
    supervise([sys.executable, "-m", "tests.test_watchdog", "fixture"])


class Watchdog(unittest.TestCase):
    def test_supervisor_retries_sqlite_full_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Settings(Path(folder)))
            job, _ = store.create(Image.new("RGB", (40, 24)))
            with store.connection(True) as conn:
                conn.execute(
                    "UPDATE jobs SET state='geometry_running',attempt='attempt',deadline=? WHERE id=?",
                    (now() + 30, job),
                )
                conn.execute("INSERT INTO worker VALUES(1,?,?)", (now(), "fixture"))

            class FullOnceStore:
                cfg = store.cfg

                def __init__(self):
                    self.failed = False

                @contextmanager
                def connection(self, write=False):
                    if write and not self.failed:
                        self.failed = True
                        error = sqlite3.OperationalError("database or disk is full")
                        error.sqlite_errorcode = sqlite3.SQLITE_FULL
                        raise error
                    with store.connection(write) as conn:
                        yield conn

            retrying = FullOnceStore()
            self.assertFalse(reset_worker_state(retrying))
            with store.connection() as conn:
                row = conn.execute(
                    "SELECT state,attempt FROM jobs WHERE id=?", (job,)
                ).fetchone()
                self.assertEqual(tuple(row), ("geometry_running", "attempt"))
                self.assertEqual(
                    conn.execute("SELECT count(*) FROM worker").fetchone()[0], 1
                )

            self.assertTrue(reset_worker_state(retrying))
            with store.connection() as conn:
                row = conn.execute(
                    "SELECT state,error_code,attempt,deadline FROM jobs WHERE id=?",
                    (job,),
                ).fetchone()
                self.assertEqual(tuple(row), ("failed", "interrupted", None, None))
                self.assertEqual(
                    conn.execute("SELECT count(*) FROM worker").fetchone()[0], 0
                )

            with store.connection(True) as conn:
                conn.execute("INSERT INTO worker VALUES(1,?,?)", (now(), "fixture"))
            cleanup_retrying = FullOnceStore()
            self.assertFalse(clear_worker_row(cleanup_retrying))
            with store.connection() as conn:
                self.assertEqual(
                    conn.execute("SELECT count(*) FROM worker").fetchone()[0], 1
                )
            self.assertTrue(clear_worker_row(cleanup_retrying))
            with store.connection() as conn:
                self.assertEqual(
                    conn.execute("SELECT count(*) FROM worker").fetchone()[0], 0
                )

            class BusyStore:
                cfg = store.cfg

                def connection(self, write=False):
                    error = sqlite3.OperationalError("database is locked")
                    error.sqlite_errorcode = sqlite3.SQLITE_BUSY
                    raise error

            with self.assertRaises(sqlite3.OperationalError):
                reset_worker_state(BusyStore())
            with self.assertRaises(sqlite3.OperationalError):
                clear_worker_row(BusyStore())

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
