"""
Check the built site in a real browser, served the way GitHub Pages serves it.

Usage:
    python web/check.py --browser chrome      # or msedge
"""

import argparse
import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

SITE = Path(__file__).resolve().parent.parent / "site"
PREFIX = "/dlproject/"  # project pages live below the domain root


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
    }

    def translate_path(self, path):
        if not path.startswith(PREFIX):
            return str(SITE / "does-not-exist")
        return super().translate_path("/" + path[len(PREFIX):])

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", default="chrome", choices=["chrome", "msedge"])
    parser.add_argument("--screenshot", help="Save a picture of the sample result here")
    args = parser.parse_args()

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(SITE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    origin = f"http://127.0.0.1:{server.server_port}"

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=args.browser, args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
        page = browser.new_page(viewport={"width": 1280, "height": 860}, permissions=["camera"])
        problems, outside = [], []
        page.on("pageerror", lambda e: problems.append(str(e)))
        page.on("console", lambda m: print(f"  console {m.type}: {m.text[:300]}") if m.type == "error" else None)
        page.on("request", lambda r: outside.append(f"{r.method} {r.url}")
                if not r.url.startswith((origin + PREFIX, "blob:", "data:")) or r.method != "GET" else None)
        page.goto(origin + PREFIX)

        page.click("#sampleBtn")
        expect(page.locator("#people")).to_have_text("2", timeout=60_000)
        print("sample:", page.inner_text("#people"), "people,", page.inner_text("#time"))

        page.select_option("#zone", "left")
        expect(page.locator("#inZone")).to_have_text("2", timeout=20_000)
        expect(page.locator("#alerts li")).to_have_count(1)
        page.select_option("#zone", "right")
        expect(page.locator("#inZone")).to_have_text("0", timeout=20_000)
        if args.screenshot:
            page.select_option("#zone", "left")
            expect(page.locator("#inZone")).to_have_text("2", timeout=20_000)
            page.screenshot(path=args.screenshot)
        print("zones: ok")

        page.click("#cameraBtn")
        expect(page.locator("#status")).to_have_text("Watching the camera.", timeout=30_000)
        page.wait_for_timeout(2000)
        print("camera: ok,", page.inner_text("#time"))
        page.click("#cameraBtn")
        expect(page.locator("#status")).to_have_text("Camera stopped.")
        browser.close()

    server.shutdown()
    assert not problems, problems
    assert not outside, f"The page contacted another site or sent data: {outside}"
    print("No picture or other data left the page.")


if __name__ == "__main__":
    main()
