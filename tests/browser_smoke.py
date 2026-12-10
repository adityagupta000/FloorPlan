"""Run from repository root after npm run build, with Chromium and Python Playwright."""

import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import numpy as np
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
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.goto(url)
                page.get_by_label("Floor plan image").set_input_files(
                    dict(
                        name="plan.jpeg",
                        mimeType="image/jpeg",
                        buffer=picture("JPEG").getvalue(),
                    )
                )
                page.get_by_role("button", name="Upload plan").click()
                page.get_by_role("button", name="Run segmentation").click()
                page.get_by_label("Tool").select_option("brush")
                page.get_by_label("Brush class").select_option("2")
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).wait_for()
                button = page.get_by_role("button", name="Confirm review and generate")
                from playwright.sync_api import expect

                expect(button).to_be_enabled()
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
                expect(button).to_be_enabled()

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

                button.click()
                with page.expect_download() as download:
                    page.get_by_role("button", name="Download GLB").click()
                assert Path(download.value.path()).read_bytes()[:4] == b"glTF"
                page.locator('[aria-label="3D model preview"][aria-busy="false"] canvas').wait_for()
                assert not errors, errors
                browser.close()
                print(
                    "PASS: browser JPEG upload, segmentation, scrolled/resized brush target, "
                    f"saved revision 2 bounds {actual_bounds}, review, geometry, "
                    "GLB download and WebGL canvas"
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
