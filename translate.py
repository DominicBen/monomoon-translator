#!/usr/bin/env python3
"""Translate pictures written in a custom symbol alphabet.

The key picture holds 26 symbols in reading order (left to right, top to
bottom), standing for A to Z. Every other picture is cut into symbols, and each
symbol is replaced by the letter of the most similar symbol in the key.

A picture is read in several ways, differing in which pixels are taken as ink,
and the reading that matches the key best wins.
"""

import argparse
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from hashlib import sha1
from itertools import chain
from pathlib import Path
from string import ascii_uppercase
from typing import TypeAlias

import cv2
import numpy as np
import numpy.typing as npt

ICON_COLOR: tuple[int, int, int] = (143, 244, 244)  # BGR of the game's moon icon
CANVAS: int = 48  # size of the normalized symbol used for comparison
PIECE_SCORE: float = 0.85  # similarity each piece of a split symbol must reach
MAX_SPLIT_ASPECT: float = 4.0  # widest box (width / height) that may be split
# Width-to-height changes that are tried, from about half to twice as wide.
STRETCHES: tuple[float, ...] = tuple(float(np.exp(k / 10)) for k in range(-7, 8))
STRETCH_COST: float = 0.03  # favors unstretched when the fit is about as good
STRETCH_SAMPLE: int = 24  # number of symbols used to estimate the stretch
GOOD_MATCH: float = 0.6  # similarity above which a symbol counts for a reading
SIZE_PENALTY: float = 0.25  # how much odd symbol sizes count against a reading
SPLIT_READINGS: int = 3  # most promising readings examined for touching symbols
MAX_SYMBOLS: int = 5000  # a reading with more blobs than this is noise
COLOR_GROUPS: tuple[int, ...] = (2, 3, 4)  # numbers of main colors to try

# Array types
Mask: TypeAlias = npt.NDArray[np.uint8]  # picture: 255 on ink, 0 on paper
Labels: TypeAlias = npt.NDArray[np.int32]  # picture: blob number of each pixel
Floats: TypeAlias = npt.NDArray[np.float32]


@dataclass
class Box:
    """A symbol (or part of one): bounding box plus its connected components."""

    x0: int
    y0: int
    x1: int
    y1: int
    ids: list[int]

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    def merge(self, other: "Box") -> "Box":
        return Box(min(self.x0, other.x0), min(self.y0, other.y0),
                   max(self.x1, other.x1), max(self.y1, other.y1),
                   self.ids + other.ids)


def read_color(path: str | Path) -> npt.NDArray[np.uint8]:
    """Read a picture as 8-bit color, exiting with a message if that fails."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"error: cannot read image '{path}'")
    return img.astype(np.uint8)


def load_ink(path: str | Path) -> Mask:
    """Read a picture and return a mask that is 255 on ink and 0 on paper."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"error: cannot read image '{path}'")
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        # Put transparent pictures on a background that contrasts with the ink.
        alpha = img[:, :, 3:] / 255.0
        visible = img[:, :, :3][img[:, :, 3] > 128]
        backdrop: int = 0 if visible.size and visible.mean() > 128 else 255
        img = (img[:, :, :3] * alpha + backdrop * (1 - alpha)).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Make the paper lighter than the ink. Ink covers less area than paper, so
    # light-on-dark pictures are the ones where most pixels fall on the dark side.
    # (A dark background alone is not enough: the ink may be darker still.)
    _, bright = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if np.count_nonzero(bright) < bright.size / 2:
        img = 255 - img

    # Flatten uneven lighting (for photos): estimate the paper and divide it out.
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 3)  # stray bright pixels are not paper
    size: int = max(15, (min(small.shape) // 8) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    paper = cv2.GaussianBlur(paper, (0, 0), size / 3)
    paper = cv2.resize(paper, (img.shape[1], img.shape[0]))
    flat = cv2.divide(img, paper, scale=255)

    threshold, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Cap the threshold so that paper grain on a blank area is not taken as ink.
    return np.where(flat <= min(threshold, 215), 255, 0).astype(np.uint8)


def load_outlined_inks(path: str | Path) -> list[Mask]:
    """Like load_ink, for game text that is close to its background.

    Yellowish text, text at the brightest level of a dimmed screenshot and text
    barely lighter than a dark background are picked out, keeping only blobs
    surrounded by a darker outline. A last mask takes whatever is bluer than the
    usual background, which separates pale text from a brown dotted pattern.
    """
    img = read_color(path)
    _, green, red = cv2.split(img.astype(np.float32))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    low, high = np.percentile(gray, (0.5, 99.5))
    yellow: Mask = (red > 1.065 * np.maximum(green, 1)).astype(np.uint8)
    brightest: Mask = (gray > low + 0.75 * (high - low)).astype(np.uint8)
    blue = img[:, :, 0]
    usual: int = int(np.bincount(blue.ravel()).argmax())
    bluer: Mask = np.where(blue > usual + 8, 255, 0).astype(np.uint8)
    background: int = int(np.bincount(gray.ravel()).argmax())
    lighter: Mask = (gray > background).astype(np.uint8)
    return [*(keep_outlined(mask, gray) for mask in (yellow, brightest, lighter)), bluer]


def keep_outlined(candidates: Mask, gray: Mask) -> Mask:
    """Keep the candidate blobs that are mostly surrounded by darker pixels."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    ink = np.zeros_like(candidates)
    reach: int = 4  # how far around a blob to look for the outline, in pixels
    for i in range(1, count):
        x, y, w, h, _ = stats[i]
        area = (slice(max(0, y - reach), y + h + reach),
                slice(max(0, x - reach), x + w + reach))
        blob = labels[area] == i
        grown = cv2.dilate(blob.astype(np.uint8), np.ones((2 * reach + 1,) * 2, np.uint8))
        around = (grown > 0) & (candidates[area] == 0)
        if around.any() and np.mean(gray[area][around] < 0.75 * np.median(gray[area][blob])) > 0.7:
            ink[area][blob] = 255
    return ink


def find_icon(path: str | Path) -> npt.NDArray[np.bool_]:
    """Pixels of the pale moon icon, which can lie on top of the text."""
    difference = np.abs(read_color(path).astype(np.int16) - ICON_COLOR)
    return np.asarray(difference.max(axis=2) <= 4, np.bool_)


def find_parts(ink: Mask, min_area: int) -> tuple[Labels, list[Box]]:
    """Return the label map and one Box per connected blob of ink."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    parts: list[Box] = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area >= min_area:
            parts.append(Box(x, y, x + w, y + h, [i]))
    return labels.astype(np.int32), parts


@dataclass
class Band:
    """A horizontal strip of the picture and the parts inside it."""

    top: int
    bottom: int
    parts: list[Box]


def split_lines(parts: list[Box], line_gap: float) -> list[list[Box]]:
    """Group parts into text lines, top to bottom."""
    bands: list[Band] = []
    for part in sorted(parts, key=lambda p: p.y0):
        if bands and part.y0 <= bands[-1].bottom:
            bands[-1].bottom = max(bands[-1].bottom, part.y1)
            bands[-1].parts.append(part)
        else:
            bands.append(Band(part.y0, part.y1, [part]))
    if not bands:
        return []

    # Re-join bands separated by a tiny gap, e.g. a dot floating above a symbol.
    typical: float = float(np.percentile([b.bottom - b.top for b in bands], 75))
    lines: list[Band] = [bands[0]]
    for band in bands[1:]:
        if band.top - lines[-1].bottom < line_gap * typical:
            lines[-1].bottom = max(lines[-1].bottom, band.bottom)
            lines[-1].parts += band.parts
        else:
            lines.append(band)
    return [line.parts for line in lines]


def merge_stacked(parts: list[Box]) -> list[Box]:
    """Join parts that share horizontal space; they belong to the same symbol."""
    boxes: list[Box] = []
    for part in sorted(parts, key=lambda p: p.x0):
        if boxes and part.x0 < boxes[-1].x1:
            boxes[-1] = boxes[-1].merge(part)
        else:
            boxes.append(part)
    return boxes


def line_height(lines: list[list[Box]]) -> float:
    return float(np.median([max(b.y1 for b in ln) - min(b.y0 for b in ln) for ln in lines]))


def merge_close(line: list[Box], max_gap: float) -> list[Box]:
    """Join neighbouring boxes whose horizontal gap is at most max_gap pixels."""
    out: list[Box] = [line[0]]
    for box in line[1:]:
        if box.x0 - out[-1].x1 <= max_gap:
            out[-1] = out[-1].merge(box)
        else:
            out.append(box)
    return out


def split_columns(parts: list[Box]) -> list[list[Box]]:
    """Separate text on either side of vertical divider lines, and drop those."""
    if not parts:
        return []
    typical: float = float(np.percentile([p.h for p in parts], 75))
    dividers = sorted((p for p in parts if p.h > 2.5 * typical and p.h > 8 * p.w),
                      key=lambda p: p.x0)
    columns: list[list[Box]] = [[] for _ in range(len(dividers) + 1)]
    for part in parts:
        # Anything in line with a divider (such as its dotted end) belongs to it.
        if not any(part.x0 < d.x1 and part.x1 > d.x0 for d in dividers):
            columns[sum(part.x0 >= d.x1 for d in dividers)].append(part)
    return [column for column in columns if column]


def segment(ink: Mask, args: argparse.Namespace) -> tuple[Labels, list[list[Box]]]:
    """Cut an ink mask into lines of symbols, one column of text after another."""
    labels, parts = find_parts(ink, args.min_area)
    lines = [merge_stacked(p)
             for column in split_columns(parts)
             for p in split_lines(column, args.line_gap)]
    return labels, lines


def normalize(labels: Labels, box: Box, stretch: float = 1.0) -> Floats:
    """Cut out one symbol and scale it onto a square canvas, keeping its shape.

    A symbol from a picture that was stretched sideways is first narrowed by the
    same factor.
    """
    crop = np.isin(labels[box.y0:box.y1, box.x0:box.x1], box.ids).astype(np.float32)
    inner: int = CANVAS - 8
    width: float = box.w / stretch
    scale: float = inner / max(width, box.h)
    w, h = max(1, round(width * scale)), max(1, round(box.h * scale))
    interp: int = cv2.INTER_AREA if h < box.h else cv2.INTER_LINEAR
    canvas: Floats = np.zeros((CANVAS, CANVAS), np.float32)
    x, y = (CANVAS - w) // 2, (CANVAS - h) // 2
    canvas[y:y + h, x:x + w] = cv2.resize(crop, (w, h), interpolation=interp)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 1.2).astype(np.float32)  # tolerate small differences
    canvas -= canvas.mean()
    return canvas.ravel() / (np.linalg.norm(canvas) + 1e-9)


@dataclass
class Key:
    shapes: Floats  # 26 normalized symbols
    sizes: Floats  # 26 (width, height) pairs in key pixels
    join_gap: float  # widest gap inside one symbol, relative to line height


def load_key(path: str | Path, args: argparse.Namespace) -> Key:
    labels, lines = segment(load_ink(path), args)
    found: int = sum(len(ln) for ln in lines)
    join_gap: float = 0.0

    # If some symbols consist of side-by-side pieces, join the closest pieces
    # until exactly 26 symbols remain.
    if found > 26:
        height: float = line_height(lines)
        while sum(len(ln) for ln in lines) > 26:
            gaps = [(ln[i + 1].x0 - ln[i].x1, n, i)
                    for n, ln in enumerate(lines) for i in range(len(ln) - 1)]
            if not gaps:
                break
            gap, n, i = min(gaps)
            lines[n][i:i + 2] = [lines[n][i].merge(lines[n][i + 1])]
            join_gap = max(join_gap, gap / height)

    boxes: list[Box] = [b for ln in lines for b in ln]
    if args.debug:
        letters: str = ascii_uppercase if len(boxes) == 26 else "?" * len(boxes)
        save_debug(path, boxes, letters, args.debug)
    if len(boxes) != 26:
        sys.exit(f"error: found {len(boxes)} symbols in the key, expected 26.\n"
                 "Run with --debug DIR to see the boxes, then adjust --min-area "
                 "(specks counted as symbols) or --line-gap (symbols split "
                 "into two lines). Symbols must not touch each other.")

    return Key(np.stack([normalize(labels, b) for b in boxes]),
               np.array([(b.w, b.h) for b in boxes], np.float32),
               join_gap)


def compare(
    labels: Labels, boxes: list[Box], key: Key, stretch: float = 1.0
) -> Floats:
    """Shape similarity of each symbol (row) to each key symbol (column)."""
    shapes = np.stack([normalize(labels, b, stretch) for b in boxes])
    return np.asarray(shapes @ key.shapes.T, np.float32)


def similarity(labels: Labels, box: Box, key: Key, stretch: float = 1.0) -> float:
    """Shape similarity of one symbol to its best match in the key."""
    return float(compare(labels, [box], key, stretch).max())


def crop_columns(labels: Labels, box: Box, x0: int, x1: int) -> Box | None:
    """The part of a symbol between columns x0 and x1, with a tight box."""
    pixels = np.isin(labels[box.y0:box.y1, x0:x1], box.ids)
    rows, cols = np.flatnonzero(pixels.any(axis=1)), np.flatnonzero(pixels.any(axis=0))
    if not rows.size:
        return None
    return Box(x0 + int(cols[0]), box.y0 + int(rows[0]),
               x0 + int(cols[-1]) + 1, box.y0 + int(rows[-1]) + 1, box.ids)


def split_touching(
    labels: Labels, box: Box, key: Key, stretch: float = 1.0
) -> list[Box]:
    """Cut apart symbols that touch each other.

    A box is only cut if it matches nothing well and every piece matches a key
    symbol closely. Otherwise it is returned unchanged.
    """
    # Boxes much wider than a few symbols are background shapes, not text.
    if (box.w > MAX_SPLIT_ASPECT * stretch * box.h
            or similarity(labels, box, key, stretch) >= 0.7):
        return [box]
    step: int = max(1, box.w // 64)  # limits the work on large pictures

    @cache
    def solve(start: int) -> tuple[float, tuple[Box, ...]]:
        """Best way to read the columns from start on: (worst score, pieces)."""
        rest = crop_columns(labels, box, start, box.x1)
        if rest is None:
            return -1.0, ()
        best: tuple[float, tuple[Box, ...]] = (similarity(labels, rest, key, stretch), (rest,))
        if best[0] >= PIECE_SCORE:
            return best
        for cut in range(start + 2, box.x1 - 1, step):
            left = crop_columns(labels, box, start, cut)
            if left is None:
                continue
            score = similarity(labels, left, key, stretch)
            if score < PIECE_SCORE or score <= best[0]:
                continue
            tail_score, tail = solve(cut)
            if min(score, tail_score) > best[0]:
                best = (min(score, tail_score), (left, *tail))
        return best

    score, pieces = solve(box.x0)
    return list(pieces) if score >= PIECE_SCORE else [box]


def cluster_inks(img: npt.NDArray[np.uint8]) -> Iterator[Mask]:
    """One mask for each of the picture's main colors, except the commonest.

    This does not depend on which colors a picture uses, so it copes with
    recolored, inverted, rescaled and compressed pictures.
    """
    pixels = img.reshape(-1, 3)
    sample = pixels[::max(1, len(pixels) // 20000)].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    chunk: int = 1_000_000  # pixels handled at a time, to limit memory use
    for k in COLOR_GROUPS:
        if len(sample) < k:
            return
        cv2.setRNGSeed(0)  # the same picture always gives the same result
        centers = cv2.kmeans(sample, k, np.empty(0), criteria, 2,
                             cv2.KMEANS_PP_CENTERS)[2]
        nearest = np.empty(len(pixels), np.uint8)
        for start in range(0, len(pixels), chunk):
            part = pixels[start:start + chunk].astype(np.float32)
            distances = np.stack([((part - c) ** 2).sum(axis=1) for c in centers])
            nearest[start:start + chunk] = distances.argmin(axis=0)
        common: int = int(np.bincount(nearest, minlength=k).argmax())
        for group in range(k):
            if group != common:
                mask = np.where(nearest == group, 255, 0).astype(np.uint8)
                yield mask.reshape(img.shape[:2])


def candidate_inks(path: str | Path) -> Iterator[Mask]:
    """Every way of telling ink from paper, without repeats or the moon icon."""
    icon = find_icon(path)
    seen: set[bytes] = set()
    for mask in chain([load_ink(path)], load_outlined_inks(path),
                      cluster_inks(read_color(path))):
        mask[icon] = 0
        digest: bytes = sha1(mask.tobytes()).digest()
        if digest not in seen:
            seen.add(digest)
            yield mask


@dataclass
class Reading:
    """One way of cutting a picture into symbols."""

    labels: Labels
    lines: list[list[Box]]
    stretch: float  # how much wider the symbols are than in the key
    shapes: Floats  # similarity of each symbol to each key symbol

    @property
    def boxes(self) -> list[Box]:
        return [b for line in self.lines for b in line]


def match_quality(best: Floats) -> float:
    """Score a whole reading: good matches add to it, poor ones subtract.

    Counting every symbol favors a reading that finds all of the text over one
    that finds only a few symbols very well.
    """
    return float((best - GOOD_MATCH).sum())


def estimate_stretch(labels: Labels, boxes: list[Box], key: Key) -> float:
    """Find the sideways stretch at which the symbols best match the key."""
    sample: list[Box] = sorted(boxes, key=lambda b: -b.w * b.h)[:STRETCH_SAMPLE]

    def fit(stretch: float) -> float:
        best = compare(labels, sample, key, stretch).max(axis=1)
        return float(best.mean()) - STRETCH_COST * abs(float(np.log(stretch)))

    return max(STRETCHES, key=fit)


def read_symbols(ink: Mask, key: Key, args: argparse.Namespace) -> Reading | None:
    """Cut a mask into symbols and compare the shape of each with the key."""
    labels, lines = segment(ink, args)
    if lines and key.join_gap:
        max_gap: float = key.join_gap * 1.15 * line_height(lines)
        lines = [merge_close(ln, max_gap) for ln in lines]
    boxes: list[Box] = [b for ln in lines for b in ln]
    if not boxes or len(boxes) > MAX_SYMBOLS:
        return None
    stretch: float = estimate_stretch(labels, boxes, key)
    return Reading(labels, lines, stretch, compare(labels, boxes, key, stretch))


def split_reading(reading: Reading, key: Key) -> Reading:
    """The same reading with touching symbols cut apart."""
    labels, stretch = reading.labels, reading.stretch
    lines = [[piece for b in line
              for piece in split_touching(labels, b, key, stretch)]
             for line in reading.lines]
    boxes: list[Box] = [b for ln in lines for b in ln]
    return Reading(labels, lines, stretch, compare(labels, boxes, key, stretch))


def choose_letters(
    reading: Reading, key: Key, size_weight: float
) -> tuple[npt.NDArray[np.intp], Floats]:
    """Pick a key symbol for each symbol, using both shape and size.

    Also returns how far each symbol's size is from that of the one picked.
    """
    sizes: Floats = np.array(
        [(b.w / reading.stretch, b.h) for b in reading.boxes], np.float32)
    # The picture may be at a different scale than the key. Estimate that scale
    # from a first guess by shape, then use size to separate look-alikes.
    first: npt.NDArray[np.intp] = reading.shapes.argmax(axis=1)
    scale: float = float(np.median(sizes.max(axis=1) / key.sizes[first].max(axis=1)))
    ratios: Floats = (sizes[:, None, :] / (key.sizes[None] * scale)).astype(np.float32)
    mismatch: Floats = np.minimum(np.abs(np.log(ratios)).mean(axis=2), 1.0).astype(np.float32)
    best: npt.NDArray[np.intp] = (reading.shapes - size_weight * mismatch).argmax(axis=1)
    return best, mismatch[np.arange(len(best)), best]


def recognize(
    path: str | Path, key: Key, args: argparse.Namespace
) -> tuple[list[list[Box]], list[str], float]:
    """Find the lines of symbols in a picture and the letter for each symbol.

    Also returns how much the picture is stretched sideways.
    """
    # Read the picture in each of the ways available and keep the most
    # promising readings. Only those are checked for touching symbols.
    readings: list[Reading] = []
    for ink in candidate_inks(path):
        reading = read_symbols(ink, key, args)
        if reading:
            readings.append(reading)
            readings.sort(key=lambda r: -match_quality(r.shapes.max(axis=1)))
            del readings[SPLIT_READINGS:]
    if not readings:
        return [], [], 1.0

    def quality(reading: Reading) -> float:
        _, mismatch = choose_letters(reading, key, args.size_weight)
        return match_quality(reading.shapes.max(axis=1) - SIZE_PENALTY * mismatch)

    chosen: Reading = max((split_reading(r, key) for r in readings), key=quality)
    best, _ = choose_letters(chosen, key, args.size_weight)
    letters: list[str] = [
        ascii_uppercase[k] if chosen.shapes[i, k] >= args.min_score else "?"
        for i, k in enumerate(best)
    ]
    if args.debug:
        save_debug(path, chosen.boxes, letters, args.debug)
    return chosen.lines, letters, chosen.stretch


def join_text(
    lines: list[list[Box]], letters: list[str], space: float, stretch: float = 1.0
) -> str:
    """Put the letters together into lines of text, adding spaces between words."""
    if not lines:
        return ""
    # A gap much wider than usual between two symbols is a space between words.
    height: float = line_height(lines)
    remaining: Iterator[str] = iter(letters)
    text: list[str] = []
    for line in lines:
        row: str = next(remaining)
        for left, right in zip(line, line[1:]):
            if right.x0 - left.x1 > space * stretch * height:
                row += " "
            row += next(remaining)
        text.append(row)
    return "\n".join(text)


def translate(path: str | Path, key: Key, args: argparse.Namespace) -> str:
    lines, letters, stretch = recognize(path, key, args)
    return join_text(lines, letters, args.space, stretch)


def save_debug(
    path: str | Path, boxes: list[Box], letters: Sequence[str], folder: str | Path
) -> None:
    """Save a copy of the picture with each detected symbol boxed and labelled."""
    img = read_color(path)
    for box, letter in zip(boxes, letters):
        cv2.rectangle(img, (box.x0, box.y0), (box.x1, box.y1), (0, 0, 255), 1)
        cv2.putText(img, letter, (box.x0, max(12, box.y0 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
    out: Path = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{Path(path).stem}_debug.png"), img)


def build_parser() -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key", help="picture with the 26 symbols for A-Z, in order")
    parser.add_argument("images", nargs="+", help="pictures to translate")
    parser.add_argument("-o", "--output", help="also write the translation to this file")
    parser.add_argument("--debug", metavar="DIR", help="save pictures showing what was detected")
    parser.add_argument("--space", type=float, default=0.45,
                        help="gap that counts as a space, as a fraction of line height (default: %(default)s)")
    parser.add_argument("--line-gap", type=float, default=0.2,
                        help="vertical gaps below this fraction of line height stay in one line (default: %(default)s)")
    parser.add_argument("--min-area", type=int, default=8,
                        help="ignore blobs with fewer pixels than this (default: %(default)s)")
    parser.add_argument("--min-score", type=float, default=0.5,
                        help="similarity from 0 to 1 below which a symbol prints as ? (default: %(default)s)")
    parser.add_argument("--size-weight", type=float, default=0.25,
                        help="how much symbol size matters when matching (default: %(default)s)")
    return parser


def main() -> None:
    args: argparse.Namespace = build_parser().parse_args()

    key: Key = load_key(args.key, args)
    results: list[str] = []
    for path in args.images:
        text: str = translate(path, key, args)
        results.append(f"== {path} ==\n{text}" if len(args.images) > 1 else text)
    output: str = "\n\n".join(results)
    print(output)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
