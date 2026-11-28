"""Tests for the code that connects the web page to the translator."""

import json
import sys
from pathlib import Path

from PIL import Image

from conftest import ROOT

sys.path.insert(0, str(ROOT / "web"))

import bridge  # noqa: E402

KEY: Path = ROOT / "characters.png"


def test_key_boxes_cover_the_alphabet() -> None:
    assert len(json.loads(bridge.key_boxes())) == 26


def test_translate_picture_returns_text_and_symbols() -> None:
    result = json.loads(bridge.translate_picture(str(KEY), 0.45))
    assert result["text"].replace(" ", "") == "ABCDEFGHIJKLM\nNOPQRSTUVWXYZ"
    assert [symbol[4] for symbol in result["symbols"]] == list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def test_wide_spacing_setting_removes_spaces() -> None:
    result = json.loads(bridge.translate_picture(str(KEY), 5.0))
    assert result["text"] == "ABCDEFGHIJKLM\nNOPQRSTUVWXYZ"


def test_blank_picture(tmp_path: Path) -> None:
    Image.new("RGB", (100, 40), "white").save(tmp_path / "blank.png")
    result = json.loads(bridge.translate_picture(str(tmp_path / "blank.png"), 0.45))
    assert result == {"text": "", "symbols": []}


def test_unreadable_file(tmp_path: Path) -> None:
    (tmp_path / "notes.png").write_text("not a picture")
    result = json.loads(bridge.translate_picture(str(tmp_path / "notes.png"), 0.45))
    assert "error" in result


def test_too_large_picture(tmp_path: Path) -> None:
    Image.new("L", (4000, 2100), 255).save(tmp_path / "huge.png")
    result = json.loads(bridge.translate_picture(str(tmp_path / "huge.png"), 0.45))
    assert "too large" in result["error"]
