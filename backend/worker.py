"""One long-lived predictor per worker, fenced publication and external supervision."""

import json
import logging
import os
import signal
import sqlite3
import subprocess
import sys
import time
from PIL import Image
from .config import Settings
from .inference import Predictor
from .images import Problem, read_mask, render_labels
from .jobs import Store, calibration, now

log = logging.getLogger("worker")


def process(store, row, predictor):
    job = row["id"]
    started = time.monotonic()
    files = []
    warnings = []
    try:
        segment = row["state"] == "segment_running"
        with store.connection() as conn:
            path = store.path(conn, row, "source" if segment else "labels")
        version = 1 if segment else row["mask_revision"]
        if segment:
            with Image.open(path) as image:
                labels = predictor.predict(image)
            if labels.shape != (row["height"], row["width"]) or not labels.any():
                raise Problem("unusable_plan", 422)
            for kind, img in zip(("labels", "preview"), render_labels(labels)):
                files.append(
                    store.save(job, kind, version, lambda f: img.save(f, "PNG"))
                )
            warnings = ["review_segmentation"]
        else:
            from .obj_generator import build_scene, export_scene

            params = json.loads(row["params"])
            scale = calibration(params["calibration"], row["width"], row["height"])
            scene, warnings = build_scene(
                read_mask(path),
                scale,
                params.get("vertical_dimensions"),
                params.get("opening_overrides"),
                row["mask_revision"],
            )
            for kind in ("glb", "obj"):
                content = export_scene(scene, kind)
                files.append(store.save(job, kind, version, lambda f: f.write(content)))
        with store.connection(True) as conn:
            changed = conn.execute(
                "UPDATE jobs SET state=?,revision=revision+1,mask_revision=?,attempt=NULL,deadline=NULL,warnings=? WHERE id=? AND attempt=? AND state=? AND deadline>? AND expires_at>?",
                (
                    "review" if segment else "completed",
                    version,
                    json.dumps(warnings),
                    job,
                    row["attempt"],
                    row["state"],
                    now(),
                    now(),
                ),
            )
            if changed.rowcount != 1:
                raise Problem("attempt_expired", 409)
            store.register(conn, files)
        outcome = "committed"
    except Exception as exc:
        outcome = exc.code if isinstance(exc, Problem) else "processing_failed"
        log.error(
            json.dumps(
                dict(
                    job_id=job,
                    stage=row["state"],
                    exception=type(exc).__name__,
                    code=outcome,
                )
            )
        )
        with store.connection(True) as conn:
            conn.execute(
                "UPDATE jobs SET state='failed',revision=revision+1,error_code=?,attempt=NULL,deadline=NULL WHERE id=? AND attempt=?",
                (outcome, job, row["attempt"]),
            )
    log.info(
        json.dumps(
            dict(
                job_id=job,
                stage=row["state"],
                attempt=row["attempt"],
                outcome=outcome,
                seconds=round(time.monotonic() - started, 3),
            )
        )
    )


def run():
    if sys.platform == "linux" and "FP_SUPERVISOR_PID" in os.environ:
        import ctypes

        expected = int(os.environ["FP_SUPERVISOR_PID"])
        if (
            ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0
            or os.getppid() != expected
        ):
            raise SystemExit("Supervisor unavailable")
    store = Store(Settings.env())
    predictor = Predictor.env()
    while True:
        with store.connection(True) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO worker VALUES(1,?,?)",
                (now(), predictor.identity),
            )
        row = store.claim(predictor.identity)
        if row:
            process(store, row, predictor)
        else:
            time.sleep(0.5)


def stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _log_storage_full(stage, exc):
    code = getattr(exc, "sqlite_errorcode", None)
    if not isinstance(code, int) or code & 0xFF != sqlite3.SQLITE_FULL:
        return False
    log.error(
        json.dumps(
            dict(
                stage=stage,
                exception=type(exc).__name__,
                sqlite_errorcode=code,
                outcome="storage_full",
            )
        )
    )
    return True


def reset_worker_state(store):
    try:
        with store.connection(True) as conn:
            conn.execute("DELETE FROM worker")
            conn.execute(
                "UPDATE jobs SET state='failed',revision=revision+1,error_code='interrupted',attempt=NULL,deadline=NULL WHERE state IN ('segment_running','geometry_running')"
            )
    except sqlite3.OperationalError as exc:
        if not _log_storage_full("supervisor_recovery", exc):
            raise
        return False
    return True


def clear_worker_row(store):
    try:
        with store.connection(True) as conn:
            conn.execute("DELETE FROM worker")
    except sqlite3.OperationalError as exc:
        if not _log_storage_full("supervisor_worker_cleanup", exc):
            raise
        return False
    return True


def supervise(child_command=None):
    import fcntl

    store = Store(Settings.env())
    with (store.cfg.root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if not reset_worker_state(store):
                time.sleep(2)
                continue
            child = subprocess.Popen(
                child_command or [sys.executable, "-m", "backend.worker", "child"],
                env={**os.environ, "FP_SUPERVISOR_PID": str(os.getpid())},
            )
            try:
                startup = time.monotonic()
                while child.poll() is None:
                    with store.connection() as conn:
                        overdue = conn.execute(
                            "SELECT 1 FROM jobs WHERE attempt IS NOT NULL AND deadline<=?",
                            (now(),),
                        ).fetchone()
                        seen = conn.execute("SELECT seen FROM worker").fetchone()
                        busy = conn.execute(
                            "SELECT 1 FROM jobs WHERE attempt IS NOT NULL"
                        ).fetchone()
                    if (
                        overdue
                        or (
                            not seen and time.monotonic() - startup > store.cfg.deadline
                        )
                        or (seen and not busy and seen[0] < now() - 30)
                    ):
                        break
                    time.sleep(1)
            finally:
                stop_child(child)
                clear_worker_row(store)
            time.sleep(2)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def terminate(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    run() if sys.argv[1:] == ["child"] else supervise()
