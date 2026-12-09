"""Run from repository root after npm run build, with Chromium and Python Playwright."""

import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server
from backend.app import create_app
from backend.config import Settings
from backend.jobs import Store
from backend.worker import process
from tests.test_pipeline import SyntheticPredictor, picture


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
            for _ in range(60):
                try:
                    with urllib.request.urlopen(url, timeout=1):
                        break
                except OSError:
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
                page.get_by_role(
                    "button", name="Confirm review and generate"
                ).wait_for()
                button = page.get_by_role("button", name="Confirm review and generate")
                from playwright.sync_api import expect

                expect(button).to_be_enabled()
                page.locator(".plan-view canvas").click(position={"x": 35, "y": 35})
                page.get_by_role("button", name="Save corrections").click()
                expect(button).to_be_enabled()
                button.click()
                with page.expect_download() as download:
                    page.get_by_role("button", name="Download GLB").click()
                assert Path(download.value.path()).read_bytes()[:4] == b"glTF"
                page.locator('[aria-label="3D model preview"][aria-busy="false"] canvas').wait_for()
                assert not errors, errors
                browser.close()
                print(
                    "PASS: browser JPEG upload, segmentation, mask edit/save, review, geometry, GLB download and WebGL canvas"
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
