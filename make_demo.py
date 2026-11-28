#!/usr/bin/env python3
"""Create a random symbol alphabet and a message written with it, for testing."""

import argparse
import random
from pathlib import Path
from string import ascii_uppercase

from PIL import Image, ImageDraw

SIZE: int = 80  # symbol size in pixels


def random_symbol(rng: random.Random) -> Image.Image:
    """A connected shape: random strokes through points on a 4x4 grid."""
    img: Image.Image = Image.new("L", (SIZE, SIZE), 255)
    draw: ImageDraw.ImageDraw = ImageDraw.Draw(img)
    grid: list[int] = [8 + i * (SIZE - 16) // 3 for i in range(4)]
    point: tuple[int, int] = (rng.choice(grid), rng.choice(grid))
    for _ in range(rng.randint(4, 6)):
        nxt: tuple[int, int] = (rng.choice(grid), rng.choice(grid))
        draw.line([point, nxt], fill=0, width=7)
        draw.ellipse([nxt[0] - 3, nxt[1] - 3, nxt[0] + 3, nxt[1] + 3], fill=0)
        point = nxt
    return img.crop(Image.eval(img, lambda v: 255 - v).getbbox())


def write(
    rows: list[list[Image.Image | None]], path: Path, scale: float = 1.0
) -> None:
    """Draw rows of symbols; None in a row is a space between words."""
    cell, space = SIZE + 14, 70
    width: int = max(sum(space if s is None else s.width + 14 for s in row) for row in rows)
    page: Image.Image = Image.new("L", (width + 80, len(rows) * (cell + 30) + 60), 255)
    for n, row in enumerate(rows):
        x, bottom = 40, 40 + n * (cell + 30) + SIZE
        for symbol in row:
            if symbol is None:
                x += space
            else:
                page.paste(symbol, (x, bottom - symbol.height))
                x += symbol.width + 14
    page = page.resize((round(page.width * scale), round(page.height * scale)), Image.Resampling.LANCZOS)
    page.save(path)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", nargs="*",
                        default=["THE QUICK BROWN FOX", "JUMPS OVER THE LAZY DOG"],
                        help="one argument per line of text")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", default="demo")
    args: argparse.Namespace = parser.parse_args()

    rng: random.Random = random.Random(args.seed)
    symbols: list[Image.Image] = [random_symbol(rng) for _ in ascii_uppercase]
    alphabet: dict[str, Image.Image] = dict(zip(ascii_uppercase, symbols))

    out: Path = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    key_rows: list[list[Image.Image | None]] = []
    for start in (0, 9, 18):
        row: list[Image.Image | None] = []
        for symbol in symbols[start:start + 9]:
            row += [symbol, None]
        key_rows.append(row[:-1])
    write(key_rows, out / "key.png")

    rows: list[list[Image.Image | None]] = [[alphabet.get(c) for c in line.upper() if c in alphabet or c == " "]
            for line in args.message]
    write(rows, out / "message.png", scale=0.7)
    print(f"wrote {out / 'key.png'} and {out / 'message.png'}")


if __name__ == "__main__":
    main()
