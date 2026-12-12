import hashlib
import json
import math
import os
import secrets
import shutil
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from .images import Problem
from .measurements import (
    DEFAULT_VERTICAL_DIMENSIONS,
    ESTIMATED_LONGEST_SIDE_M,
    LEGACY_VERTICAL_DIMENSIONS,
)


def now():
    return int(time.time())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        cfg.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = cfg.root / "jobs.sqlite"
        with self.connection() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                conn.executescript(
                    (Path(__file__).parent / "migrations/001_jobs.sql").read_text()
                )
                version = 1
            if version == 1:
                conn.execute("BEGIN IMMEDIATE")
                for row in conn.execute("SELECT id,params FROM jobs").fetchall():
                    params = json.loads(row["params"]) if row["params"] else {}
                    dimensions = params.get("vertical_dimensions", {})
                    if not isinstance(dimensions, dict):
                        raise RuntimeError("Invalid saved vertical dimensions")
                    params.setdefault("calibration", None)
                    params["vertical_dimensions"] = {
                        **LEGACY_VERTICAL_DIMENSIONS,
                        **dimensions,
                    }
                    params.setdefault(
                        "vertical_dimensions_explicit", sorted(dimensions)
                    )
                    params.setdefault("opening_overrides", {})
                    conn.execute(
                        "UPDATE jobs SET params=? WHERE id=?",
                        (json.dumps(params, sort_keys=True), row["id"]),
                    )
                conn.execute("PRAGMA user_version=2")
            elif version != 2:
                raise RuntimeError("Unsupported database schema")

    @contextmanager
    def connection(self, write=False):
        conn = sqlite3.connect(self.db, timeout=5, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def directory(self, job):
        if uuid.UUID(job).hex != job:
            raise ValueError("Invalid internal id")
        path = self.cfg.root / job
        if path.is_symlink():
            raise RuntimeError("Invalid storage directory")
        return path

    def save(self, job, kind, version, writer):
        folder = self.directory(job)
        folder.mkdir(mode=0o700, exist_ok=True)
        key = uuid.uuid4().hex
        temp = folder / (key + ".tmp")
        try:
            with temp.open("xb") as out:
                writer(out)
                out.flush()
                os.fsync(out.fileno())
            with temp.open("rb") as content:
                checksum = hashlib.file_digest(content, "sha256").hexdigest()
            size = temp.stat().st_size
            if not size:
                raise Problem("empty_artifact", 422)
            temp.rename(folder / key)
            fd = os.open(folder, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            return job, kind, version, key, size, checksum
        finally:
            temp.unlink(missing_ok=True)

    def register(self, conn, files):
        conn.executemany("INSERT INTO artifacts VALUES(?,?,?,?,?,?)", files)

    def path(self, conn, row, kind):
        version = 0 if kind == "source" else row["mask_revision"]
        artifact = conn.execute(
            "SELECT key FROM artifacts WHERE job=? AND kind=? AND version=?",
            (row["id"], kind, version),
        ).fetchone()
        if not artifact:
            raise Problem("artifact_pending", 409)
        path = self.directory(row["id"]) / artifact["key"]
        if path.is_symlink() or not path.is_file():
            raise Problem("artifact_unavailable", 503)
        return path

    def owner(self, conn, job, token):
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
        if (
            not secrets.compare_digest(
                digest(token), row["token_hash"] if row else "0" * 64
            )
            or not row
        ):
            raise Problem("not_found", 404)
        if row["expires_at"] <= now() or row["state"] == "expired":
            raise Problem("expired", 410)
        return row

    def admit(self, conn, client):
        conn.execute("DELETE FROM admissions WHERE stamp<=?", (now() - 3600,))
        if (
            conn.execute(
                "SELECT count(*) FROM admissions WHERE client=?", (client,)
            ).fetchone()[0]
            >= self.cfg.per_hour
        ):
            raise Problem("rate_limit", 429)
        if conn.execute("SELECT count(*) FROM jobs").fetchone()[0] >= self.cfg.max_jobs:
            raise Problem("capacity", 503)
        if shutil.disk_usage(self.cfg.root).free < self.cfg.free_bytes:
            raise Problem("storage_capacity", 503)
        conn.execute("INSERT INTO admissions VALUES(?,?)", (client, now()))

    def create(self, image):
        job, token = uuid.uuid4().hex, secrets.token_urlsafe(32)
        params = json.dumps(
            {
                "calibration": None,
                "vertical_dimensions": DEFAULT_VERTICAL_DIMENSIONS,
                "vertical_dimensions_explicit": [],
                "opening_overrides": {},
            },
            sort_keys=True,
        )
        source = self.save(job, "source", 0, lambda out: image.save(out, "PNG"))
        try:
            with self.connection(True) as conn:
                if (
                    conn.execute("SELECT count(*) FROM jobs").fetchone()[0]
                    >= self.cfg.max_jobs
                ):
                    raise Problem("capacity", 503)
                created = now()
                conn.execute(
                    "INSERT INTO jobs(id,token_hash,created,expires_at,width,height,state,params) VALUES(?,?,?,?,?,?,'uploaded',?)",
                    (
                        job,
                        digest(token),
                        created,
                        created + self.cfg.ttl,
                        *image.size,
                        params,
                    ),
                )
                self.register(conn, [source])
            return job, token
        except Exception:
            shutil.rmtree(self.directory(job))
            raise

    def claim(self, model_id):
        for _ in range(5):
            try:
                with self.connection(True) as conn:
                    row = conn.execute(
                        "SELECT * FROM jobs WHERE state IN ('segment_queued','geometry_queued') AND expires_at>? ORDER BY created,id LIMIT 1",
                        (now(),),
                    ).fetchone()
                    if not row:
                        return None
                    attempt = uuid.uuid4().hex
                    conn.execute(
                        "UPDATE jobs SET state=?,revision=revision+1,attempt=?,deadline=?,model_id=COALESCE(model_id,?) WHERE id=?",
                        (
                            row["state"].replace("_queued", "_running"),
                            attempt,
                            min(now() + self.cfg.deadline, row["expires_at"]),
                            model_id,
                            row["id"],
                        ),
                    )
                    return dict(
                        conn.execute(
                            "SELECT * FROM jobs WHERE id=?", (row["id"],)
                        ).fetchone()
                    )
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode not in (
                    sqlite3.SQLITE_BUSY,
                    sqlite3.SQLITE_LOCKED,
                ):
                    raise
                time.sleep(0.05)
        return None


def calibration(value, w, h):
    if value is None:
        return ESTIMATED_LONGEST_SIDE_M / max(w, h)

    def number(v):
        return type(v) in (int, float) and abs(v) <= 1e9 and math.isfinite(v)

    if not isinstance(value, dict) or set(value) != {"a", "b", "unit", "distance"}:
        raise Problem("invalid_calibration", 422)
    points = [value["a"], value["b"]]
    for p in points:
        if (
            not isinstance(p, list)
            or len(p) != 2
            or not all(map(number, p))
            or not (0 <= p[0] < w and 0 <= p[1] < h)
        ):
            raise Problem("invalid_calibration", 422)
    sep = math.dist(*points)
    if (
        sep < 1
        or not number(value["distance"])
        or value["distance"] <= 0
        or value["unit"] not in ("m", "cm", "ft")
    ):
        raise Problem("invalid_calibration", 422)
    scale = value["distance"] * {"m": 1, "cm": 0.01, "ft": 0.3048}[value["unit"]] / sep
    if not 0.01 <= scale * max(w, h) <= 10000:
        raise Problem("extent_limit", 422)
    return scale
