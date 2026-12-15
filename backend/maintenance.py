"""Explicit local maintenance. Never register a scheduler automatically."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import uuid
from .config import Settings
from .jobs import Store, now


def verify(store):
    with store.connection() as conn:
        if (
            conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            or conn.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise ValueError("Database integrity check failed")
        n = 0
        for row in conn.execute("SELECT * FROM artifacts"):
            if uuid.UUID(row["key"]).hex != row["key"]:
                raise ValueError("Invalid storage key")
            path = store.directory(row["job"]) / row["key"]
            if path.is_symlink() or path.stat().st_size != row["bytes"]:
                raise ValueError("Artifact size mismatch")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["digest"]:
                    raise ValueError("Artifact digest mismatch")
            n += 1
        return {"verified_artifacts": n}


def cleanup(store, apply=False, limit=50):
    if not 1 <= limit <= 1000:
        raise ValueError("Invalid batch size")
    with store.connection(True) as conn:
        rows = conn.execute(
            "SELECT id FROM jobs WHERE expires_at<=? AND attempt IS NULL ORDER BY expires_at LIMIT ?",
            (now(), limit),
        ).fetchall()
        if apply:
            for row in rows:
                folder = store.directory(row["id"])
                if folder.exists():
                    shutil.rmtree(folder)
                conn.execute("DELETE FROM jobs WHERE id=?", (row["id"],))
        return {"eligible": len(rows), "removed": len(rows) if apply else 0}


def snapshot(store, dest, restore=False):
    """Copy committed metadata and artifacts into a fresh directory on one filesystem."""
    dest = dest.resolve()
    if dest.exists() or dest.is_relative_to(store.cfg.root.resolve()):
        raise ValueError("Use a new external destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent))
    try:
        with (
            store.connection(True) as conn,
            sqlite3.connect(stage / "jobs.sqlite") as target,
        ):
            cutoff = now()
            source_version = conn.execute("PRAGMA user_version").fetchone()[0]
            target.executescript("\n".join(conn.iterdump()))
            target.execute(f"PRAGMA user_version={source_version}")
            target.execute("DELETE FROM worker")
            target.execute("DELETE FROM admissions")
            target.execute("PRAGMA foreign_keys=ON")
            target.execute(
                "DELETE FROM artifacts WHERE job IN (SELECT id FROM jobs WHERE expires_at<=?)",
                (cutoff,),
            )
            target.execute("DELETE FROM jobs WHERE expires_at<=?", (cutoff,))
            target.execute(
                "UPDATE jobs SET state='failed',error_code='interrupted',revision=revision+1,attempt=NULL,deadline=NULL WHERE attempt IS NOT NULL"
            )
            target.commit()
            if target.execute("PRAGMA foreign_key_check").fetchone():
                raise ValueError("Snapshot foreign-key check failed")
            for row in target.execute("SELECT job,key FROM artifacts"):
                job, key = row
                if uuid.UUID(key).hex != key:
                    raise ValueError("Invalid artifact name")
                src = store.directory(job) / key
                if src.is_symlink():
                    raise ValueError("Unexpected link")
                (stage / job).mkdir(exist_ok=True)
                shutil.copyfile(src, stage / job / key)
        result = verify(Store(Settings(stage)))
        stage.rename(dest)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("inspect", "cleanup", "backup", "restore", "verify")
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()
    if args.command == "restore":
        if (
            not args.backup
            or not (args.backup / "jobs.sqlite").is_file()
            or not args.destination
        ):
            parser.error("Provide --backup and a new --destination")
        result = snapshot(
            Store(Settings(args.backup.resolve())), args.destination, True
        )
    else:
        store = Store(Settings.env())
        if args.command == "backup":
            if not args.destination:
                parser.error("Provide --destination")
            result = snapshot(store, args.destination)
        elif args.command == "verify":
            result = verify(store)
        else:
            result = cleanup(store, args.command == "cleanup" and args.apply)
    print(json.dumps(result))
