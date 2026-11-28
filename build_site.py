#!/usr/bin/env python3
"""Assemble the website into _site/ from web/, the translator and the key.

The Python runtime (Pyodide) is downloaded once, checked against the
fingerprints below and served from the site itself, so visitors never run code
from a third-party server.
"""

import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent
PYODIDE_URL: str = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/"
# SHA-256 of every downloaded file. Update these together with the version.
PYODIDE_FILES: dict[str, str] = {
    "pyodide.mjs":
        "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide.asm.mjs":
        "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "pyodide.asm.wasm":
        "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
    "python_stdlib.zip":
        "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "pyodide-lock.json":
        "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl":
        "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
    "opencv_python-4.11.0.86-cp314-cp314-pyemscripten_2026_0_wasm32.whl":
        "469a8ba6758ec4e0bce12436da977a1db3a953e320927c3f55ca6233a5d20acf",
}


def verify(data: bytes, expected: str, name: str) -> None:
    """Stop the build if a file is not exactly the one expected."""
    actual: str = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"error: {name} has fingerprint {actual}, expected {expected}")


def fetch(name: str, expected: str, cache: Path) -> Path:
    """Return a verified copy of a Pyodide file, downloading it if needed."""
    path: Path = cache / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return path
    with urllib.request.urlopen(PYODIDE_URL + name, timeout=120) as response:
        data: bytes = response.read()
    verify(data, expected, name)
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def stamp_versions(site: Path) -> None:
    """Make browsers fetch a changed stylesheet or script straight away.

    Without this, a cached old file can be used with a new page.
    """
    page: Path = site / "index.html"
    text: str = page.read_text(encoding="utf-8")
    for name in ("style.css", "app.js"):
        version: str = hashlib.sha256((site / name).read_bytes()).hexdigest()[:10]
        text = text.replace(f'"{name}"', f'"{name}?v={version}"')
    page.write_text(text, encoding="utf-8")


def main() -> None:
    site: Path = ROOT / "_site"
    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(ROOT / "web", site, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("translate.py", "characters.png"):
        shutil.copy(ROOT / name, site / name)
    stamp_versions(site)
    (site / "pyodide").mkdir()
    for name, fingerprint in PYODIDE_FILES.items():
        source: Path = fetch(name, fingerprint, ROOT / ".cache" / "pyodide")
        shutil.copy(source, site / "pyodide" / name)
    print(f"built {site}")


if __name__ == "__main__":
    main()
