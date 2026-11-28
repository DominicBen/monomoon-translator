"""Tests for the website's security measures."""

import hashlib
import re
import shutil
from pathlib import Path

import pytest

import build_site
from conftest import ROOT


def test_changed_download_is_rejected() -> None:
    good: str = hashlib.sha256(b"original").hexdigest()
    build_site.verify(b"original", good, "file")
    with pytest.raises(SystemExit):
        build_site.verify(b"tampered", good, "file")


def test_page_has_a_content_security_policy() -> None:
    page: str = (ROOT / "web" / "index.html").read_text()
    assert "Content-Security-Policy" in page
    assert "default-src 'none'" in page
    assert "unsafe-" not in page


@pytest.mark.parametrize("name", ["index.html", "app.js", "worker.js", "style.css"])
def test_no_code_is_loaded_from_other_sites(name: str) -> None:
    source: str = (ROOT / "web" / name).read_text()
    external = re.findall(r"""(?:src=|import\(|importScripts\(|url\()\s*["']https?://[^"']+""", source)
    assert not external
    assert "jsdelivr" not in source
    assert "innerHTML" not in source


def test_page_links_carry_a_version(tmp_path: Path) -> None:
    for name in ("index.html", "style.css", "app.js"):
        shutil.copy(ROOT / "web" / name, tmp_path / name)
    build_site.stamp_versions(tmp_path)
    page: str = (tmp_path / "index.html").read_text()
    assert re.search(r'href="style\.css\?v=[0-9a-f]{10}"', page)
    assert re.search(r'src="app\.js\?v=[0-9a-f]{10}"', page)
