"""Production WSGI entry point: waitress-serve --call backend.app:create_app."""

import json
import logging
import os
import shutil
import sqlite3
import threading
import uuid
from flask import Flask, g, jsonify, request, send_file
from werkzeug.exceptions import HTTPException
from .config import Settings
from .images import Problem, decode_upload, read_mask, render_labels
from .jobs import Store, calibration, digest, now
from .obj_generator import (
    DEFAULT_DOOR_HEAD_HEIGHT_M,
    DEFAULT_WALL_HEIGHT_M,
    DEFAULT_WINDOW_HEAD_HEIGHT_M,
    DEFAULT_WINDOW_SILL_HEIGHT_M,
    hosted_openings,
    hosted_openings_from_shapes,
    detached_openings_from_shapes,
    fitted_outline_from_shapes,
    fit_boundaries,
    footprints,
    normalize_vertical_inputs,
)


def create_app(config=None):
    cfg = config or Settings.env()
    store = Store(cfg)
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=cfg.file_bytes + 65536, MAX_FORM_PARTS=3)
    app.logger.setLevel(logging.INFO)
    upload_slots = threading.BoundedSemaphore(2)
    prefix = "/api/v1"
    allowed = {
        "source": "image/png",
        "preview": "image/png",
        "labels": "image/png",
        "glb": "model/gltf-binary",
        "obj": "text/plain",
    }

    @app.before_request
    def begin():
        g.request_id = uuid.uuid4().hex

    @app.after_request
    def finish(response):
        response.headers.update(
            {
                "X-Request-ID": g.request_id,
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            }
        )
        if response.status_code in (429, 503):
            response.headers["Retry-After"] = "5"
        app.logger.info(
            json.dumps(
                dict(
                    request_id=g.request_id,
                    route=str(request.url_rule),
                    status=response.status_code,
                    job_id=g.get("authorized_job"),
                )
            )
        )
        return response

    @app.errorhandler(Exception)
    def error(exc):
        if isinstance(exc, Problem):
            code, status = exc.code, exc.status
        elif isinstance(exc, HTTPException):
            code, status = exc.name.lower().replace(" ", "_"), exc.code
        else:
            code, status = (
                ("temporarily_unavailable", 503)
                if isinstance(exc, (OSError, sqlite3.Error))
                else ("internal_error", 500)
            )
            app.logger.error(
                json.dumps(dict(request_id=g.request_id, exception=type(exc).__name__))
            )
        return jsonify(
            error={"code": code, "message": code.replace("_", " ").capitalize() + "."},
            request_id=g.request_id,
        ), status

    def owner(conn, job):
        auth = request.headers.get("Authorization", "")
        row = store.owner(conn, job, auth[7:] if auth.startswith("Bearer ") else "")
        g.authorized_job = job
        return row

    def status(conn, row):
        params = json.loads(row["params"]) if row["params"] else None
        kinds = [
            r[0]
            for r in conn.execute(
                "SELECT kind FROM artifacts WHERE job=? AND (kind='source' OR version=?) ORDER BY kind",
                (row["id"], row["mask_revision"]),
            )
        ]
        return dict(
            job_id=row["id"],
            state=row["state"],
            revision=row["revision"],
            mask_revision=row["mask_revision"],
            width_px=row["width"],
            height_px=row["height"],
            expires_at=row["expires_at"],
            available_artifacts=kinds,
            error_code=row["error_code"],
            warnings=json.loads(row["warnings"]),
            suitability="needs_review" if row["mask_revision"] else None,
            scale_mode=(
                "calibrated"
                if params["calibration"]
                else "estimated"
            )
            if params
            else None,
            scale_m_per_px=(
                calibration(params["calibration"], row["width"], row["height"])
                if params
                else None
            ),
            vertical_dimensions=(
                {
                    "wall_height": DEFAULT_WALL_HEIGHT_M,
                    "door_head_height": DEFAULT_DOOR_HEAD_HEIGHT_M,
                    "window_sill_height": DEFAULT_WINDOW_SILL_HEIGHT_M,
                    "window_head_height": DEFAULT_WINDOW_HEAD_HEIGHT_M,
                    **params.get("vertical_dimensions", {}),
                }
                if params
                else None
            ),
            vertical_dimensions_explicit=(
                sorted(params.get("vertical_dimensions", {}).keys())
                if params
                else []
            ),
            opening_overrides=(
                params.get("opening_overrides", {}) if params else {}
            ),
        )

    @app.get(prefix + "/health/live")
    def live():
        return jsonify(status="alive")

    @app.get(prefix + "/health/ready")
    def ready():
        with store.connection(True) as conn:
            worker = conn.execute("SELECT * FROM worker WHERE slot=1").fetchone()
            busy = conn.execute(
                "SELECT 1 FROM jobs WHERE state IN ('segment_running','geometry_running') AND deadline>?",
                (now(),),
            ).fetchone()
            healthy = (
                worker
                and worker["model_id"] == os.getenv("FP_MODEL_ID", worker["model_id"])
                and (worker["seen"] >= now() - 10 or busy)
            )
        if not healthy or shutil.disk_usage(cfg.root).free < cfg.free_bytes:
            raise Problem("unready", 503)
        return jsonify(status="ready")

    @app.post(prefix + "/jobs")
    def create():
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            raise Problem("origin_denied", 403)
        if not upload_slots.acquire(False):
            raise Problem("capacity", 503)
        try:
            with store.connection(True) as conn:
                store.admit(conn, digest(request.remote_addr or "local"))
            if (
                set(request.files) != {"image"}
                or len(request.files.getlist("image")) != 1
                or request.form
            ):
                raise Problem("expected_one_image")
            file = request.files["image"]
            if file.stream.seek(0, 2) > cfg.file_bytes:
                raise Problem("image_limit", 413)
            file.stream.seek(0)
            image = decode_upload(file.stream, file.filename, cfg)
            job, token = store.create(image)
            g.authorized_job = job
            with store.connection() as conn:
                result = status(conn, store.owner(conn, job, token))
            return jsonify(**result, access_token=token), 201
        finally:
            upload_slots.release()

    @app.get(prefix + "/jobs/<job>")
    def get_status(job):
        with store.connection() as conn:
            return jsonify(status(conn, owner(conn, job)))

    @app.get(prefix + "/jobs/<job>/openings")
    def get_openings(job):
        with store.connection() as conn:
            row = owner(conn, job)
            if row["state"] not in ("review", "completed") or row["mask_revision"] is None:
                raise Problem("state_conflict", 409)
            revision = row["mask_revision"]
            path = store.path(conn, row, "labels")
            width, height = row["width"], row["height"]
        labels = read_mask(path, (width, height))
        shapes = fit_boundaries(labels, footprints(labels))
        openings = hosted_openings_from_shapes(shapes, revision)
        detached = detached_openings_from_shapes(shapes, revision)
        outline = fitted_outline_from_shapes(shapes)
        with store.connection() as conn:
            current = owner(conn, job)
            if current["state"] not in ("review", "completed") or current["mask_revision"] != revision:
                raise Problem("revision_conflict", 409)
        return jsonify(
            mask_revision=revision,
            openings=openings,
            detached_openings=detached,
            fitted_outline=outline,
        )

    @app.post(prefix + "/jobs/<job>/<stage>")
    def enqueue(job, stage):
        if stage not in ("segment", "geometry"):
            raise Problem("not_found", 404)
        if request.content_length is None or request.content_length > 8192:
            raise Problem("body_limit", 413)
        body = request.get_json()
        if stage == "segment":
            with store.connection(True) as conn:
                row = owner(conn, job)
                if body != {}:
                    raise Problem("invalid_command")
                params = None
                expected = "uploaded"
                if row["state"] == expected:
                    conn.execute(
                        "UPDATE jobs SET state=?, revision=revision+1, params=? WHERE id=?",
                        (stage + "_queued", params, job),
                    )
                elif row["state"] in (stage + "_queued", stage + "_running"):
                    pass
                elif row["state"] in (
                    "review",
                    "geometry_queued",
                    "geometry_running",
                    "completed",
                ):
                    return jsonify(status(conn, row))
                else:
                    raise Problem("state_conflict", 409)
                return jsonify(status(conn, owner(conn, job))), 202

        with store.connection() as conn:
            row = owner(conn, job)
        allowed_fields = {
            "calibration",
            "review_confirmed",
            "mask_revision",
            "vertical_unit",
            "dimensions",
            "opening_overrides",
        }
        if (
            not isinstance(body, dict)
            or set(body) - allowed_fields
            or body.get("review_confirmed") is not True
        ):
            raise Problem("review_required")
        if (
            type(body.get("mask_revision")) is not int
            or body["mask_revision"] != row["mask_revision"]
        ):
            raise Problem("revision_conflict", 409)
        value = body.get("calibration")
        calibration(value, row["width"], row["height"])
        override_input = body.get("opening_overrides", [])
        if not isinstance(override_input, list):
            raise Problem("invalid_opening_overrides", 422)
        openings = []
        if override_input:
            if row["state"] != "review":
                raise Problem("state_conflict", 409)
            with store.connection() as conn:
                current = owner(conn, job)
                if current["mask_revision"] != row["mask_revision"]:
                    raise Problem("revision_conflict", 409)
                path = store.path(conn, current, "labels")
            openings = hosted_openings(
                read_mask(path, (row["width"], row["height"])),
                row["mask_revision"],
            )
        dimensions, opening_overrides = normalize_vertical_inputs(
            body.get("vertical_unit", "m"),
            body.get("dimensions", {}),
            override_input,
            openings,
            row["mask_revision"],
        )
        params_dict = dict(calibration=value, mask_revision=row["mask_revision"])
        if dimensions or opening_overrides:
            params_dict["vertical_dimensions"] = dimensions
            params_dict["opening_overrides"] = opening_overrides
        params = json.dumps(params_dict, sort_keys=True, allow_nan=False)

        with store.connection(True) as conn:
            row = owner(conn, job)
            if row["mask_revision"] != body["mask_revision"]:
                raise Problem("revision_conflict", 409)
            expected = "uploaded" if stage == "segment" else "review"
            if row["state"] == expected:
                conn.execute(
                    "UPDATE jobs SET state=?, revision=revision+1, params=? WHERE id=?",
                    (stage + "_queued", params, job),
                )
            elif (
                row["state"] in (stage + "_queued", stage + "_running")
                and row["params"] == params
            ):
                pass
            elif (
                stage == "geometry"
                and row["state"] == "completed"
                and row["params"] == params
            ) or (
                stage == "segment"
                and row["state"]
                in ("review", "geometry_queued", "geometry_running", "completed")
            ):
                return jsonify(status(conn, row))
            else:
                raise Problem("state_conflict", 409)
            return jsonify(status(conn, owner(conn, job))), 202

    @app.get(prefix + "/jobs/<job>/artifacts/<kind>")
    def artifact(job, kind):
        with store.connection(True) as conn:
            row = owner(conn, job)
            if kind not in allowed:
                raise Problem("not_found", 404)
            path = store.path(conn, row, kind)
            return send_file(
                path,
                mimetype=allowed[kind],
                download_name=(
                    "floorplan." + kind if kind in ("glb", "obj") else kind + ".png"
                ),
                conditional=False,
                etag=False,
            )

    @app.put(prefix + "/jobs/<job>/mask")
    def edit(job):
        with store.connection() as conn:
            row = owner(conn, job)
        if row["state"] != "review" or request.headers.get("If-Match") != str(
            row["mask_revision"]
        ):
            raise Problem("revision_conflict", 409)
        if request.mimetype != "image/png":
            raise Problem("unsupported_format", 415)
        if row["mask_revision"] >= 32:
            raise Problem("edit_limit", 429)
        if shutil.disk_usage(cfg.root).free < cfg.free_bytes:
            raise Problem("storage_capacity", 503)
        import io

        try:
            labels = read_mask(
                io.BytesIO(request.get_data()), (row["width"], row["height"])
            )
        except (ValueError, OSError):
            raise Problem("invalid_mask_format", 422) from None
        if not labels.any():
            raise Problem("unusable_plan", 422)
        version = row["mask_revision"] + 1
        with store.connection(True) as conn:
            current = owner(conn, job)
            if current["state"] != "review" or current["mask_revision"] != version - 1:
                raise Problem("revision_conflict", 409)
            files = [
                store.save(job, k, version, lambda f: img.save(f, "PNG"))
                for k, img in zip(("labels", "preview"), render_labels(labels))
            ]
            store.register(conn, files)
            conn.execute(
                "UPDATE jobs SET revision=revision+1,mask_revision=? WHERE id=?",
                (version, job),
            )
            return jsonify(status(conn, owner(conn, job)))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", debug=False)
