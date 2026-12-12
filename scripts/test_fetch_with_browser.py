"""Tests for fetch_with_browser's SharePoint rewrite and md5, on the viewer address SharePoint really returned."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fetch_with_browser import md5, sharepoint_download  # noqa: E402

VIEWER = ("https://ferhr-my.sharepoint.com/personal/kbr122017_fer_hr/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F"
          "kbr122017%5Ffer%5Fhr%2FDocuments%2FB3FD%2FB3FD%5Fmetadata%2Etar%2Egz&parent=%2Fpersonal%2Fkbr122017%5Ffer"
          "%5Fhr%2FDocuments%2FB3FD&ga=1")


def test_viewer_becomes_download_aspx_with_the_decoded_path():
    assert sharepoint_download(VIEWER) == (
        "https://ferhr-my.sharepoint.com/personal/kbr122017_fer_hr/_layouts/15/download.aspx?SourceUrl="
        "/personal/kbr122017_fer_hr/Documents/B3FD/B3FD_metadata.tar.gz")


def test_other_pages_get_no_rewrite():
    assert sharepoint_download("https://example.org/file.tar.gz") is None
    assert sharepoint_download("https://x.sharepoint.com/personal/a/_layouts/15/onedrive.aspx?parent=%2Fa") is None


def test_md5_matches_hashlib(tmp_path):
    f = tmp_path / "x.bin"
    data = bytes(range(256)) * 50_000
    f.write_bytes(data)
    assert md5(f) == hashlib.md5(data).hexdigest()
