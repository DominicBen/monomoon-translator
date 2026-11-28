"""Connects the web page to translate.py. Runs inside the browser (Pyodide)."""

import json
from pathlib import Path

import translate

KEY_PATH: Path = Path(translate.__file__).with_name("characters.png")
MAX_PIXELS: int = 8_000_000  # larger pictures take too long; matches app.js

_key: translate.Key | None = None


def _load_key() -> translate.Key:
    global _key
    if _key is None:
        args = translate.build_parser().parse_args([str(KEY_PATH), str(KEY_PATH)])
        _key = translate.load_key(KEY_PATH, args)
    return _key


def key_boxes() -> str:
    """Where each letter A to Z sits in characters.png, as JSON."""
    args = translate.build_parser().parse_args([str(KEY_PATH), str(KEY_PATH)])
    _, lines = translate.segment(translate.load_ink(KEY_PATH), args)
    return json.dumps([[b.x0, b.y0, b.w, b.h] for line in lines for b in line])


def translate_picture(path: str, space: float) -> str:
    """Translate one picture. Returns JSON with the text and symbol boxes."""
    args = translate.build_parser().parse_args(
        [str(KEY_PATH), path, "--space", str(space)])
    try:
        image = translate.read_color(path)
        if image.shape[0] * image.shape[1] > MAX_PIXELS:
            return json.dumps({"error": "That picture is too large. "
                                        "Crop it to the text and try again."})
        lines, letters, stretch = translate.recognize(path, _load_key(), args)
    except SystemExit:
        return json.dumps({"error": "That file could not be read as a picture."})
    boxes = [box for line in lines for box in line]
    return json.dumps({
        "text": translate.join_text(lines, letters, space, stretch),
        "symbols": [[b.x0, b.y0, b.w, b.h, letter]
                    for b, letter in zip(boxes, letters)],
    })
