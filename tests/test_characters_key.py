"""Regression tests for the real key, characters.png (2 rows of 13)."""

from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from string import ascii_uppercase

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import translate
from conftest import ROOT, RunCli

KEY: Path = ROOT / "characters.png"
ALPHABET: str = "A B C D E F G H I J K L M\nN O P Q R S T U V W X Y Z"
SEGMENT_ARGS: Namespace = Namespace(min_area=8, line_gap=0.2)

MESSAGES: dict[str, str] = {
    "pangram": "THE QUICK BROWN FOX\nJUMPS OVER THE LAZY DOG",
    "three-lines": "SPHINX OF BLACK QUARTZ\nJUDGE MY VOW\nHELLO",
    "two-symbols": "NO",
    "short-words": "A CAT SAT",
}


Render = Callable[[str, Path, float, int, int], None]
Picture = npt.NDArray[np.uint8]


@pytest.fixture(scope="module")
def render() -> Render:
    """Return a function that writes new messages using symbols cut from the key."""
    _, lines = translate.segment(translate.load_ink(KEY), SEGMENT_ARGS)
    symbols: list[tuple[translate.Box, int]] = [(box, min(b.y0 for b in line)) for line in lines for box in line]
    key: Image.Image = Image.open(KEY).convert("RGBA")
    background = key.getpixel((5, 5))
    tiles: dict[str, tuple[Image.Image, int]] = {}
    for letter, (box, row_top) in zip(ascii_uppercase, symbols):
        # Cut each symbol with its shadow, remembering its height on the line.
        tile: Image.Image = key.crop((box.x0 - 2, box.y0 - 2, box.x1 + 2, box.y1 + 8))
        tiles[letter] = (tile, box.y0 - row_top)

    def draw(text: str, path: Path, scale: float, gap: int, space: int) -> None:
        rows: list[str] = text.split("\n")
        page: Image.Image = Image.new("RGBA", (1600, 120 * len(rows) + 60), background)
        for n, row in enumerate(rows):
            x: int = 30
            for char in row:
                if char == " ":
                    x += space
                    continue
                tile, offset = tiles[char]
                page.paste(tile, (x, 40 + n * 120 + offset))
                x += tile.width + gap
        size: tuple[int, int] = (round(page.width * scale), round(page.height * scale))
        page.resize(size, Image.Resampling.NEAREST).save(path)

    return draw


def test_key_has_two_rows_of_13() -> None:
    _, lines = translate.segment(translate.load_ink(KEY), SEGMENT_ARGS)
    assert [len(line) for line in lines] == [13, 13]


def test_key_translates_to_the_alphabet(run_cli: RunCli) -> None:
    assert run_cli(KEY, KEY) == ALPHABET


@pytest.mark.parametrize("gap, space", [(6, 36), (16, 50)], ids=["tight", "loose"])
@pytest.mark.parametrize("scale", [0.5, 1, 2])
@pytest.mark.parametrize("text", MESSAGES.values(), ids=MESSAGES.keys())
def test_rearranged_symbols(
    render: Render,
    run_cli: RunCli,
    tmp_path: Path,
    text: str,
    scale: float,
    gap: int,
    space: int,
) -> None:
    message: Path = tmp_path / "message.png"
    render(text, message, scale, gap, space)
    assert run_cli(KEY, message) == text


def test_dim_outlined_text(render: Render, run_cli: RunCli, tmp_path: Path) -> None:
    """Text barely lighter than a dark background, told apart by its outline."""
    message: Path = tmp_path / "message.png"
    render("DIM TEXT", message, 0.5, 16, 50)
    ink = translate.load_ink(message)
    outline = cv2.dilate(ink, np.ones((9, 9), np.uint8))
    page = np.full((*ink.shape, 3), (27, 24, 62), np.uint8)  # BGR
    page[outline > 0] = (15, 16, 42)
    page[ink > 0] = (30, 27, 66)
    cv2.imwrite(str(message), page)
    assert run_cli(KEY, message) == "DIM TEXT"


Distort = Callable[[Picture], Picture]


def stretched(fx: float, fy: float) -> Distort:
    return lambda img: np.asarray(
        cv2.resize(img, None, fx=fx, fy=fy, interpolation=cv2.INTER_LINEAR), np.uint8)


def recolored(ink: tuple[int, int, int], paper: tuple[int, int, int]) -> Distort:
    """Replace the key's dark ink and olive paper with other BGR colors."""
    def apply(img: Picture) -> Picture:
        dark = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 40
        return np.where(dark[:, :, None], ink, paper).astype(np.uint8)
    return apply


def noisy(img: Picture) -> Picture:
    grain = np.random.default_rng(1).normal(0, 5, img.shape)
    return np.clip(img + grain, 0, 255).astype(np.uint8)


def compressed(img: Picture) -> Picture:
    data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])[1]
    return np.asarray(cv2.imdecode(data, cv2.IMREAD_COLOR), np.uint8)


DISTORTIONS: dict[str, Distort] = {
    "wider": stretched(1.5, 1),
    "narrower": stretched(0.7, 1),
    "taller": stretched(1, 1.5),
    "shorter": stretched(1, 0.7),
    "twice-as-tall": stretched(1, 2),
    "smoothly-enlarged": stretched(1.7, 1.7),
    "white-on-blue": recolored((255, 255, 255), (150, 60, 20)),
    "pink-on-green": recolored((180, 110, 255), (60, 120, 30)),
    "similar-grays": recolored((120, 120, 120), (140, 140, 140)),
    "noisy": noisy,
    "jpeg": compressed,
}


@pytest.mark.parametrize("distort", DISTORTIONS.values(), ids=DISTORTIONS.keys())
def test_distorted_message(
    render: Render, run_cli: RunCli, tmp_path: Path, distort: Distort
) -> None:
    text: str = MESSAGES["pangram"]
    message: Path = tmp_path / "message.png"
    render(text, message, 1, 16, 50)
    cv2.imwrite(str(message), distort(translate.read_color(message)))
    assert run_cli(KEY, message) == text
