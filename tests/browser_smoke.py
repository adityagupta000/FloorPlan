"""Run from repository root after npm run build, with Chromium and Python Playwright."""

import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import re
import urllib.request
import numpy as np
import trimesh
from PIL import Image
from pathlib import Path
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server
from backend.app import create_app
from backend.config import Settings
from backend.jobs import Store
from backend.worker import process
from tests.test_pipeline import SyntheticPredictor, picture
from backend.images import read_mask


def main():
    with tempfile.TemporaryDirectory() as d:
        cfg = Settings(Path(d).resolve())
        store = Store(cfg)
        stop = threading.Event()
        server = make_server("127.0.0.1", 5000, create_app(cfg))
        http = threading.Thread(target=server.serve_forever)
        http.start()
        model = SyntheticPredictor()

        def run():
            while not stop.is_set():
                row = store.claim(model.identity)
                if row:
                    process(store, row, model)
                else:
                    stop.wait(0.05)

        worker = threading.Thread(target=run)
        worker.start()
        web = subprocess.Popen(
            [
                "node",
                "node_modules/next/dist/bin/next",
                "start",
                "-H",
                "127.0.0.1",
                "-p",
                "3071",
            ],
            cwd="frontend",
            stdout=subprocess.DEVNULL,
        )
        try:
            url = "http://127.0.0.1:3071"
            for _ in range(120):
                try:
                    with urllib.request.urlopen(url, timeout=1):
                        break
                except OSError:
                    if web.poll() is not None:
                        raise RuntimeError(
                            f"frontend process exited with status {web.returncode}"
                        )
                    time.sleep(0.25)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    executable_path=os.environ.get("CHROMIUM")
                    or shutil.which("chromium"),
                    args=["--no-sandbox", "--enable-unsafe-swiftshader"],
                )
                page = browser.new_page()
                errors = []
                opening_requests = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.on(
                    "request",
                    lambda req: opening_requests.append(req.url)
                    if req.url.endswith("/openings")
                    else None,
                )
                page.goto(url)
                page.get_by_label("Floor plan image").set_input_files(
                    dict(
                        name="plan.jpeg",
                        mimeType="image/jpeg",
                        buffer=picture("JPEG").getvalue(),
                    )
                )
                page.get_by_role("button", name="Bring your plan into the studio").click()
                page.get_by_role("button", name="Run segmentation").click()
                page.get_by_label("Tool").select_option("brush")
                page.get_by_label("Brush class").select_option("2")
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).wait_for()
                button = page.get_by_role("button", name="Confirm review and generate")
                from playwright.sync_api import expect

                expect(button).to_be_enabled()
                page.get_by_label("Fitted outline").check()
                expect(
                    page.get_by_text("Fitted outline from saved mask revision 1")
                ).to_be_visible()
                assert len(opening_requests) == 1, opening_requests
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                )
                page.get_by_label("Saved labels").check()
                opening_selector = page.get_by_label("Hosted opening to override")
                first_window_option = page.locator(
                    'select[aria-label="Hosted opening to override"] option'
                ).filter(has_text="Window 1").first
                first_window_id = first_window_option.get_attribute("value")
                assert first_window_id
                opening_selector.select_option(first_window_id)
                page.get_by_label("Selected window sill height").fill("60")
                page.get_by_label("Selected window head height").fill("180")
                canvas = page.locator(".plan-view canvas")
                canvas.scroll_into_view_if_needed()
                page.set_viewport_size({"width": 700, "height": 500})
                canvas.scroll_into_view_if_needed()
                first_bounds = canvas.bounding_box()
                assert first_bounds is not None

                page.set_viewport_size({"width": 560, "height": 720})
                canvas.scroll_into_view_if_needed()
                bounds = canvas.bounding_box()
                assert bounds is not None
                assert bounds["width"] != first_bounds["width"]

                source_width, source_height = 40, 24
                target = (30, 18)
                control = (20, 20)
                target_x = bounds["x"] + (
                    (target[0] + 0.5) * bounds["width"] / source_width
                )
                target_y = bounds["y"] + (
                    (target[1] + 0.5) * bounds["height"] / source_height
                )
                page.mouse.click(target_x, target_y)
                page.get_by_role("button", name="Save corrections").click()
                expect(
                    page.get_by_text(
                        "The mask revision changed. Per-opening overrides were cleared"
                    )
                ).to_be_visible()
                expect(button).to_be_enabled()
                page.get_by_label("Fitted outline").check()
                expect(
                    page.get_by_text("Fitted outline from saved mask revision 2")
                ).to_be_visible()
                assert len(opening_requests) == 2, opening_requests

                with store.connection() as conn:
                    row = conn.execute(
                        "SELECT * FROM jobs ORDER BY created DESC LIMIT 1"
                    ).fetchone()
                    assert row is not None
                    assert row["mask_revision"] == 2
                    mask_path = store.path(conn, row, "labels")
                with mask_path.open("rb") as mask_file:
                    saved_labels = read_mask(mask_file)

                original = model.predict(Image.new("L", (40, 24)))
                size = max(1, round(min(source_width, source_height) / 180))
                x0 = max(0, target[0] - size)
                x1 = min(source_width, target[0] + size + 1)
                y0 = max(0, target[1] - size)
                y1 = min(source_height, target[1] + size + 1)
                changed = np.argwhere(saved_labels != original)
                actual_bounds = (
                    (int(changed[:, 1].min()), int(changed[:, 0].min())),
                    (int(changed[:, 1].max()), int(changed[:, 0].max())),
                )
                assert actual_bounds == ((x0, y0), (x1 - 1, y1 - 1)), (
                    target,
                    actual_bounds,
                    (x0, y0, x1 - 1, y1 - 1),
                )
                assert int(saved_labels[target[1], target[0]]) == 2
                assert int(saved_labels[control[1], control[0]]) == int(
                    original[control[1], control[0]]
                )
                assert int(saved_labels[y0:y1, x0:x1].min()) == 2
                assert int(saved_labels[y0:y1, x0:x1].max()) == 2
                selector = page.get_by_label("Hosted opening to override")
                updated_window_option = page.locator(
                    'select[aria-label="Hosted opening to override"] option'
                ).filter(has_text="Window 1").first
                updated_window_id = updated_window_option.get_attribute("value")
                assert updated_window_id and updated_window_id != first_window_id
                selector.select_option(updated_window_id)
                page.get_by_label("Vertical measurement unit").select_option("cm")
                page.get_by_label("Wall height").fill("320")
                page.get_by_label("Selected window sill height").fill("60")
                page.get_by_label("Selected window head height").fill("180")

                button.click()
                params = None
                row = None
                for _ in range(200):
                    with store.connection() as conn:
                        row = conn.execute(
                            "SELECT * FROM jobs ORDER BY created DESC LIMIT 1"
                        ).fetchone()
                        if row is not None and row["params"] is not None:
                            params = json.loads(row["params"])
                            if (
                                row["mask_revision"] == 2
                                and params.get("vertical_dimensions")
                                == {"wall_height": 3.2}
                                and params.get("opening_overrides", {}).get(
                                    updated_window_id
                                )
                                == {
                                    "window_head_height": 1.8,
                                    "window_sill_height": 0.6,
                                }
                            ):
                                break
                    time.sleep(0.05)
                assert row is not None
                assert params is not None
                assert row["mask_revision"] == 2
                reveal = page.locator('[aria-label="3D model preview"]')
                reveal.wait_for()
                assert int(reveal.get_attribute("data-particle-count") or "0") > 0
                assert float(reveal.get_attribute("data-sampling-setup-ms") or "-1") >= 0
                expect(reveal).to_have_attribute(
                    "data-frame-p95-ms", re.compile(r"\d+(?:\.\d)?")
                )
                expect(reveal).to_have_attribute(
                    "data-frame-quality-locked", "true", timeout=10000
                )
                particle_count = reveal.get_attribute("data-particle-count")
                setup_ms = reveal.get_attribute("data-sampling-setup-ms")
                median_ms = reveal.get_attribute("data-frame-median-ms")
                p95_ms = reveal.get_attribute("data-frame-p95-ms")
                longest_ms = reveal.get_attribute("data-frame-longest-ms")
                profile = reveal.get_attribute("data-profile")
                pixel_ratio = reveal.get_attribute("data-pixel-ratio")
                quality_changes = (
                    reveal.get_attribute("data-frame-quality-changes") or "0"
                )
                print(
                    "ASSEMBLY_METRICS "
                    f"profile={profile} particles={particle_count} "
                    f"pixel_ratio={pixel_ratio} quality_changes={quality_changes} "
                    f"setup_ms={setup_ms} "
                    f"median_frame_ms={median_ms} p95_frame_ms={p95_ms} "
                    f"longest_frame_ms={longest_ms}"
                )
                if reveal.get_attribute("data-reveal-playing") == "true":
                    page.get_by_role("button", name="Skip animation").click()
                    expect(reveal).to_have_attribute(
                        "data-reveal-playing", "false", timeout=2000
                    )
                with page.expect_download() as download:
                    page.get_by_role("button", name="Download GLB").click()
                glb = Path(download.value.path()).read_bytes()
                assert glb[:4] == b"glTF"
                with page.expect_download() as download:
                    page.get_by_role("button", name="Download OBJ").click()
                obj = Path(download.value.path()).read_bytes()
                assert b"v " in obj
                for fmt, data in (("glb", glb), ("obj", obj)):
                    imported = trimesh.load(
                        io.BytesIO(data),
                        file_type=fmt,
                        force="scene",
                        process=False,
                    )
                    assert imported.geometry
                    assert np.isfinite(imported.bounds).all()
                page.get_by_role("button", name="Top-down").click()
                page.get_by_role("button", name="Opening front").click()
                if page.get_by_label("Opening for front view").count():
                    front_selector = page.get_by_label("Opening for front view")
                    window_option = page.locator(
                        'select[aria-label="Opening for front view"] option'
                    ).filter(has_text="window").first
                    window_id = window_option.get_attribute("value")
                    assert window_id
                    front_selector.select_option(window_id)
                assert len(opening_requests) == 2, opening_requests
                page.set_viewport_size({"width": 390, "height": 844})
                preview_canvas = page.locator(
                    '[aria-label="3D model preview"][aria-busy="false"] canvas'
                )
                preview_canvas.wait_for()
                preview_canvas.press("ArrowRight")
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
                )
                page.locator('[aria-label="3D model preview"][aria-busy="false"] canvas').wait_for()
                assert not errors, errors

                reveal = page.locator('[aria-label="3D model preview"]')
                expect(reveal).to_have_attribute(
                    "data-reveal-playing", "false", timeout=2000
                )
                page.get_by_role("button", name="Perspective").click()
                expect(reveal).to_have_attribute(
                    "data-reveal-playing", "false", timeout=2000
                )

                page.get_by_role("button", name="Fullscreen preview").click()
                page.wait_for_function("() => document.fullscreenElement !== null")
                page.get_by_role("button", name="Exit fullscreen").click()
                page.wait_for_function("() => document.fullscreenElement === null")
                page.wait_for_function(
                    "() => { const viewer = document.querySelector('[aria-label=\"3D model preview\"]'); "
                    "return viewer && viewer.clientHeight < 600; }"
                )

                page.get_by_role("button", name="Start over").click()
                page.get_by_label("Floor plan image").set_input_files(
                    dict(
                        name="reduced.jpeg",
                        mimeType="image/jpeg",
                        buffer=picture("JPEG").getvalue(),
                    )
                )
                page.get_by_role("button", name="Bring your plan into the studio").click()
                page.get_by_role("button", name="Run segmentation").click()
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).wait_for()
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).click()
                reduced_reveal = page.locator('[aria-label="3D model preview"]')
                reduced_reveal.wait_for(timeout=10000)
                expect(reduced_reveal).to_have_attribute(
                    "data-reveal-playing", "true", timeout=10000
                )
                page.get_by_role("button", name="Start over").click()
                expect(
                    page.get_by_role("button", name="Bring your plan into the studio")
                ).to_be_disabled()

                page.get_by_label("Floor plan image").set_input_files(
                    dict(
                        name="reduced.jpeg",
                        mimeType="image/jpeg",
                        buffer=picture("JPEG").getvalue(),
                    )
                )
                page.get_by_role("button", name="Bring your plan into the studio").click()
                page.get_by_role("button", name="Run segmentation").click()
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).wait_for()
                page.emulate_media(reduced_motion="reduce")
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).click()
                reduced_reveal.wait_for()
                expect(reduced_reveal).to_have_attribute(
                    "data-reveal-playing", "false", timeout=5000
                )
                assert not page.get_by_role(
                    "button", name="Skip animation"
                ).count()
                browser.close()
                print(
                    "PASS: browser JPEG upload, segmentation, scrolled/resized brush target, "
                    f"saved revision 2 bounds {actual_bounds}, review, geometry, "
                    "per-opening vertical overrides, GLB/OBJ reimport and WebGL canvas"
                )
        finally:
            web.terminate()
            web.wait(timeout=10)
            stop.set()
            worker.join()
            server.shutdown()
            http.join()
            server.server_close()


if __name__ == "__main__":
    main()
