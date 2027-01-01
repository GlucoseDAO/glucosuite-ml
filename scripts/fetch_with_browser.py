# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["playwright==1.57.0"]
# ///
"""Download a file through a headless browser when a scripted download is refused (a share page, a 403 to curl).

    uv run --script scripts/fetch_with_browser.py URL OUT_FILE [--md5 HEX] [--timeout-min 120]

Opens URL in headless Chromium; if the page does not start a download itself, accepts a cookie banner if one shows
and clicks its first visible "Download" button or link (Mendeley Data's "Download All" included). The file is saved to OUT_FILE (refused when it exists) and its md5 compared with --md5 when given (a
mismatch deletes the file and fails). The proxy is taken from `https_proxy`. `PLAYWRIGHT_BROWSERS_PATH` must name
the folder of Playwright's browsers (on the large-file disk; Playwright's own default is the home folder, so an
unset variable is refused rather than filling the home quota).

On this cluster it runs on the login node: the compute nodes lack Chromium's libraries (libatk). A download is
network-bound, so run it there at low priority (`nice -n 15`).

The repository's rule (the owner, 2026-12-12): a refused scripted download goes to a headless browser next, and the
full URL is given to the owner to try by hand if this fails too.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path



def sharepoint_download(viewer_url: str) -> str | None:
    """SharePoint's direct download address for a OneDrive viewer page (`.../_layouts/15/onedrive.aspx?id=<path>`),
    or None for any other page. It works in the browser that opened the share link, which holds its cookies."""
    from urllib.parse import parse_qs, quote, urlsplit
    u = urlsplit(viewer_url)
    if not u.path.endswith("/_layouts/15/onedrive.aspx"):
        return None
    path = parse_qs(u.query).get("id", [None])[0]
    if not path:
        return None
    base = u.path[: -len("onedrive.aspx")]
    return f"{u.scheme}://{u.netloc}{base}download.aspx?SourceUrl={quote(path, safe='/')}"


COOKIE_BUTTONS = ("Accept all cookies", "Accept All Cookies", "Accept all", "Accept cookies", "I agree")


def dismiss_cookie_banner(page) -> str | None:
    """Click a cookie banner's accept button when one shows: its overlay otherwise takes the click meant for the
    Download button (Mendeley Data, 2027-01-01). Returns the button's text, or None when there was no banner."""
    for name in COOKIE_BUTTONS:
        b = page.get_by_role("button", name=name, exact=True)
        if b.count() and b.first.is_visible():
            b.first.click(timeout=5_000)
            page.wait_for_timeout(1_000)
            return name
    return None


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--md5")
    ap.add_argument("--timeout-min", type=float, default=120)
    a = ap.parse_args()
    if not os.environ.get("PLAYWRIGHT_BROWSERS_PATH"):
        raise SystemExit("set PLAYWRIGHT_BROWSERS_PATH to the browsers' folder on the large-file disk")
    if a.out.exists():
        raise SystemExit(f"{a.out} exists: not overwritten")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import TimeoutError as PWTimeout
    from playwright.sync_api import sync_playwright
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")
    ms = int(a.timeout_min * 60_000)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, proxy={"server": proxy} if proxy else None)
        page = browser.new_context(accept_downloads=True).new_page()
        try:
            with page.expect_download(timeout=30_000) as dl:
                page.goto(a.url, wait_until="commit", timeout=120_000)
            download = dl.value
            how = "the page started it"
        except PWTimeout:
            page.wait_for_load_state("networkidle", timeout=120_000)
            dismiss_cookie_banner(page)
            button = page.get_by_role("button", name="Download").or_(page.get_by_role("link", name="Download")).first
            direct = sharepoint_download(page.url)
            if direct:
                with page.expect_download(timeout=ms) as dl:
                    page.evaluate("u => { window.location.href = u; }", direct)
                download = dl.value
                how = "SharePoint's download.aspx, with the share page's cookies"
            elif button.count():
                with page.expect_download(timeout=ms) as dl:
                    button.click()
                download = dl.value
                how = "clicked Download"
            else:
                browser.close()
                raise SystemExit(f"no download started and no Download button on {page.url}; try it by hand: {a.url}")
        download.save_as(str(a.out))
        browser.close()
    got = md5(a.out)
    print(f"saved {a.out} ({a.out.stat().st_size:,} bytes; {how}); md5 {got}")
    if a.md5 and got != a.md5.lower():
        a.out.unlink()
        sys.exit(f"md5 {got} is not the expected {a.md5}: file deleted")


if __name__ == "__main__":
    main()
