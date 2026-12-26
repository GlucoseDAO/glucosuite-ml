# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["playwright==1.57.0"]
# ///
"""A picture of one of our pages, for a person to look at.

    uv run --script scripts/page_shot.py PAGE OUT.png [--width 1280] [--height 900] [--full]
        [--wait-for SELECTOR] [--click SELECTOR ...] [--settle-ms 400] [--proxy URL]

PAGE is a local HTML file or an http(s) address. A local file is served from a temporary web server on
localhost rather than opened as `file://`, because a page that fetches anything of its own behaves
differently under `file://` and the picture would not show what a reader gets.

The owner asks for a screenshot with every step that touches a page (2026-12-21: a series of pictures, one per
step), and reports are to carry figures (2026-12-26), so this is a tool rather than a line typed once. It takes
the picture and nothing else: it checks no numbers, which is `web_run_model_check.py`'s work.

`--click` clicks each selector in turn before the picture, so a tab or a fold can be opened. `--wait-for` waits
for a selector to appear first; without it the page's own load event and `--settle-ms` are all that is waited
for. Exits 1 when the page does not load, when a selector is never found, or when nothing was drawn.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import os
import sys
import threading
from pathlib import Path

LOCAL = ("http://", "https://")


def address(page: str) -> tuple[str, object | None]:
    """(the address to open, the server to close afterwards). A remote page starts no server."""
    if page.startswith(LOCAL):
        return page, None
    path = Path(page).resolve()
    if not path.is_file():
        raise SystemExit(f"no such page: {path}")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(path.parent))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/{path.name}", server


def shoot(page: str, out: Path, *, width: int, height: int, full: bool, wait_for: str | None,
          click: list[str], settle_ms: int, proxy: str | None) -> Path:
    """Open the page, click what was asked, save the picture, return its path."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright

    url, server = address(page)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as play:
            # A page we serve ourselves is never fetched through the proxy: Chromium's bypass list does not
            # spare loopback once --proxy-server is set, and the university proxy answers 503 for 127.0.0.1.
            remote = proxy if server is None else None
            browser = play.chromium.launch(proxy={"server": remote} if remote else None)
            context = browser.new_context(viewport={"width": width, "height": height})
            tab = context.new_page()
            answer = tab.goto(url, wait_until="load", timeout=90_000)
            if answer is not None and answer.status >= 400:
                raise SystemExit(f"the page answered {answer.status}: {url}")
            try:
                if wait_for:
                    tab.wait_for_selector(wait_for, timeout=60_000)
                for selector in click:
                    tab.click(selector, timeout=30_000)
            except PlaywrightTimeout as missed:
                raise SystemExit(f"a selector was never found on {url}: {missed}") from missed
            tab.wait_for_timeout(settle_ms)
            tab.screenshot(path=str(out), full_page=full)
            browser.close()
    finally:
        if server is not None:
            server.shutdown()
    if not out.is_file() or out.stat().st_size == 0:
        raise SystemExit(f"nothing was drawn into {out}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("page", help="a local HTML file or an http(s) address")
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--full", action="store_true", help="the whole page, not just the first screen")
    parser.add_argument("--wait-for", help="wait for this selector before the picture")
    parser.add_argument("--click", action="append", default=[], help="click this selector first; may be repeated")
    parser.add_argument("--settle-ms", type=int, default=400)
    parser.add_argument("--proxy", default=os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"))
    args = parser.parse_args()
    if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        raise SystemExit("PLAYWRIGHT_BROWSERS_PATH is unset: set it to the browsers folder on the large-file disk, "
                         "since Playwright's own default fills the home quota")
    out = shoot(args.page, args.out, width=args.width, height=args.height, full=args.full,
                wait_for=args.wait_for, click=args.click, settle_ms=args.settle_ms, proxy=args.proxy)
    print(f"{out} {out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(main())
