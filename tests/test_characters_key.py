"""Regression tests for the real key, characters.png (2 rows of 13)."""

from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from string import ascii_uppercase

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

# Real message pictures. They are kept out of the repository, in screenshots/.
SCREENSHOTS: dict[str, str] = {
    "banner.png": "translate.png",
    "dark_screenshot.png": "Screenshot_20261127_181903.png",
    "dim_screenshot.png": "Screenshot_20261127_181734.png",
    "dotted_pattern.png": "Screenshot_20261127_182158.png",
    "fast_slow.png": "Screenshot_20261127_212322.png",
    "four_lines.png": "Screenshot_20261127_210200.png",
    "moon_icon.png": "Screenshot_20261127_212019.png",
    "no_light.png": "Screenshot_20261127_212338.png",
    "no_moon_icon.png": "Screenshot_20261127_212051.png",
    "remember_more.png": "Screenshot_20261127_213129.png",
    "single_word.png": "Screenshot_20261127_183517.png",
    "three_lines.png": "Screenshot_20261127_182129.png",
    "touching_symbols.png": "Screenshot_20261127_183444.png",
    "two_columns.png": "Screenshot_20261127_183422.png",
    "verse_earth.png": "Screenshot_20261127_210520.png",
    "verse_sky.png": "Screenshot_20261127_210536.png",
}


def picture(name: str) -> Path:
    """Path of a real message picture, skipping the test if it is not there."""
    path: Path = ROOT / "screenshots" / SCREENSHOTS[name]
    if not path.is_file():
        pytest.skip(f"private picture {path.name} is not available")
    return path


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


def test_outlined_banner_picture(run_cli: RunCli) -> None:
    """A real message: outlined text on a dithered, shaded banner."""
    output: str = run_cli(KEY, picture("banner.png"))
    assert output == "UNDERTHEPALEMOONWELIVEANDLOVEASONE"


def test_dim_screenshot(run_cli: RunCli) -> None:
    """A real message: dimmed, outlined text only a few shades above its background."""
    output: str = run_cli(KEY, picture("dim_screenshot.png"))
    assert output == "MATERIALS"


def test_dark_screenshot(run_cli: RunCli) -> None:
    """A real message: a longer line of very dark text."""
    output: str = run_cli(KEY, picture("dark_screenshot.png"))
    assert output == "AKEYWITHINTHEPAGES"


def test_three_line_screenshot(run_cli: RunCli) -> None:
    """A real message: a centered first line above two longer ones."""
    output: str = run_cli(KEY, picture("three_lines.png"))
    assert output == "RESTING\nBOUNDBYFRAME\nOFLINKEDSOUL"


def test_dotted_pattern_screenshot(run_cli: RunCli) -> None:
    """A real message partly hidden by a dotted pattern.

    Only the parts known to read correctly are checked. The third word of the
    first line and one T in the last line are still misread.
    """
    output: str = run_cli(KEY, picture("dotted_pattern.png"))
    first, second, third = output.split("\n")
    assert first.startswith("LIT INFUSED ")
    assert second == "MAYLINGERINPASTFRAME"
    assert third.startswith("CANCROSSINTOAC")
    assert third.endswith("IVEFRAME")


def test_two_column_screenshot(run_cli: RunCli) -> None:
    """A real message: two columns split by a divider line, in three shades."""
    output: str = run_cli(KEY, picture("two_columns.png"))
    assert output == "DAZE\nDISORIENTATION\nDISEQUILIBRIUM\nINDUCE\nSLEEP"


def test_touching_symbols_screenshot(run_cli: RunCli) -> None:
    """A real message with symbols that touch each other.

    The last line holds symbols that are not in the key, so it is not checked.
    """
    output: str = run_cli(KEY, picture("touching_symbols.png"))
    assert output.split("\n")[:2] == ["RELICSARE", "NOTENOUGH"]


def test_single_word_screenshot(run_cli: RunCli) -> None:
    """A real message: one long word."""
    output: str = run_cli(KEY, picture("single_word.png"))
    assert output == "HYPNOSISTECHNIQUES"


def test_four_line_screenshot(run_cli: RunCli) -> None:
    """A real message: a longer verse on four lines."""
    output: str = run_cli(KEY, picture("four_lines.png"))
    assert output == ("IREMEMBERTHESEA\nANDTHESOUNDOFTHEWAVES\n"
                      "ASTHEYCRASHEDONTHESHORE\nSOCAREFREEANDBRAVE")


@pytest.mark.parametrize("name, lines", [
    ("verse_earth.png", ["IREMEMBERTHEEARTH", "UNDERNEATHMYFEET",
                         "WITHEACHUNFOLDINGPATH", "ICOULDFEELMYHEARTBEAT"]),
    ("verse_sky.png", ["IREMEMBERTHESKY", "LITBYFARAWAYSTARS",
                       "INMYDREAMSIWOULDWONDER", "IFTHATISWHEREYOUARE"]),
])
def test_verse_screenshot(run_cli: RunCli, name: str, lines: list[str]) -> None:
    """Real messages: two more verses on four lines."""
    output: str = run_cli(KEY, picture(name))
    assert output.split("\n") == lines


def test_moon_icon_screenshot(run_cli: RunCli) -> None:
    """A real message with the game's moon icon lying on top of the text."""
    output: str = run_cli(KEY, picture("moon_icon.png"))
    assert output == "NOWUNDERTHEMOONLIGHTIFEELFREE\nANDYET"


def test_screenshot_without_moon_icon(run_cli: RunCli) -> None:
    """The same message as above, captured without the moon icon."""
    output: str = run_cli(KEY, picture("no_moon_icon.png"))
    assert output == "NOWUNDERTHEMOONLIGHTIFEELFREE\nANDYET"


@pytest.mark.parametrize("name, text", [
    ("fast_slow.png", "FAST SLOW"),
    ("no_light.png", "NOLIGHT"),
])
def test_cyan_screenshot(run_cli: RunCli, name: str, text: str) -> None:
    """Real messages: short labels in cyan."""
    assert run_cli(KEY, picture(name)) == text


def test_two_line_screenshot(run_cli: RunCli) -> None:
    """A real message: two lines of verse."""
    output: str = run_cli(KEY, picture("remember_more.png"))
    assert output == "IWISHTOREMEMBERMORE\nBUTALLIDOISFORGET"
