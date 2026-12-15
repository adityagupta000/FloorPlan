import json
import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.config import Settings
from backend.jobs import Store, digest
from backend.maintenance import cleanup, snapshot


class MaintenanceSnapshot(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = Store(Settings(self.root / "live", free_bytes=0))

    def add_job(self, *, expires, state="completed", attempt=None):
        job = "a" * 32
        token = "maintenance-token"
        with self.store.connection(True) as conn:
            conn.execute(
                "INSERT INTO jobs("
                "id,token_hash,created,expires_at,width,height,state,revision,"
                "mask_revision,attempt,deadline,params,warnings"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job,
                    digest(token),
                    100,
                    expires,
                    40,
                    24,
                    state,
                    3,
                    1,
                    attempt,
                    None,
                    json.dumps(
                        {
                            "calibration": None,
                            "vertical_dimensions": {
                                "wall_height": 1.2,
                                "door_head_height": 1.2,
                                "window_sill_height": 0.6,
                                "window_head_height": 1.05,
                            },
                            "vertical_dimensions_explicit": [],
                            "opening_overrides": {},
                        }
                    ),
                    "[]",
                ),
            )
            conn.execute(
                "INSERT INTO artifacts(job,kind,version,key,bytes,digest)"
                " VALUES(?,?,?,?,?,?)",
                (job, "glb", 1, "b" * 32, 3, hashlib.sha256(b"glb").hexdigest()),
            )
        folder = self.store.directory(job)
        folder.mkdir(mode=0o700, exist_ok=True)
        (folder / ("b" * 32)).write_bytes(b"glb")
        return job, token

    def test_version_two_snapshot_round_trip_preserves_settings(self):
        job, token = self.add_job(expires=4100000000)
        backup = self.root / "backup"
        restored = self.root / "restore"
        snapshot(self.store, backup)
        with sqlite3.connect(backup / "jobs.sqlite") as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
            assert conn.execute(
                "SELECT params FROM jobs WHERE id=?", (job,)
            ).fetchone() is not None

        snapshot(Store(Settings(backup)), restored, True)
        with sqlite3.connect(restored / "jobs.sqlite") as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
            row = conn.execute(
                "SELECT params FROM jobs WHERE id=?", (job,)
            ).fetchone()
            params = json.loads(row[0])
            assert params["vertical_dimensions"]["wall_height"] == 1.2
            assert params["vertical_dimensions"]["window_sill_height"] == 0.6

    def test_expiry_cutoff_is_single_value_and_interrupted_attempt_reset(self):
        expired_job, _ = self.add_job(expires=200)
        running_job = "d" * 32
        with self.store.connection(True) as conn:
            conn.execute(
                "INSERT INTO jobs("
                "id,token_hash,created,expires_at,width,height,state,revision,"
                "mask_revision,attempt,deadline,params,warnings"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    running_job,
                    digest("running-token"),
                    100,
                    1000,
                    40,
                    24,
                    "segment_running",
                    2,
                    None,
                    "e" * 32,
                    500,
                    "{}",
                    "[]",
                ),
            )

        backup = self.root / "backup"
        with patch("backend.maintenance.now", return_value=250):
            result = snapshot(self.store, backup)
        assert result["verified_artifacts"] == 0
        with sqlite3.connect(backup / "jobs.sqlite") as conn:
            assert conn.execute(
                "SELECT count(*) FROM jobs WHERE id=?", (expired_job,)
            ).fetchone()[0] == 0
            row = conn.execute(
                "SELECT state,error_code,attempt,deadline FROM jobs WHERE id=?",
                (running_job,),
            ).fetchone()
            assert row == ("failed", "interrupted", None, None)

    def test_cleanup_dry_run_apply_and_active_attempt_exclusion(self):
        expired_job, _ = self.add_job(expires=200)
        active_job = "f" * 32
        with self.store.connection(True) as conn:
            conn.execute(
                "INSERT INTO jobs("
                "id,token_hash,created,expires_at,width,height,state,revision,"
                "mask_revision,attempt,deadline,params,warnings"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    active_job,
                    digest("active-token"),
                    100,
                    200,
                    40,
                    24,
                    "segment_running",
                    1,
                    None,
                    "1" * 32,
                    500,
                    "{}",
                    "[]",
                ),
            )
        with patch("backend.maintenance.now", return_value=250):
            assert cleanup(self.store)["eligible"] == 1
            assert cleanup(self.store, True)["removed"] == 1
            assert cleanup(self.store, True)["removed"] == 0
        with self.store.connection() as conn:
            assert conn.execute(
                "SELECT count(*) FROM jobs WHERE id=?", (active_job,)
            ).fetchone()[0] == 1
