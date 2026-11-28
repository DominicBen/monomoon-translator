#!/usr/bin/env python3
"""Assemble the website into _site/ from web/, the translator and the key."""

import shutil
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent


def main() -> None:
    site: Path = ROOT / "_site"
    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(ROOT / "web", site, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("translate.py", "characters.png"):
        shutil.copy(ROOT / name, site / name)
    print(f"built {site}")


if __name__ == "__main__":
    main()
