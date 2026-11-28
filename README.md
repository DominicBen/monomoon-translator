# monomoon-translator

Translates pictures written in a custom symbol alphabet, using a picture of the
26 symbols as the key.

## Shoutout to MONOMOON 🌙

This tool was made for [MONOMOON](https://store.steampowered.com/app/3285880/),
a game by Gentle Giant. Go play it!

**Spoiler warning:** only use this translator once you can translate the symbols
by hand yourself. This is an unofficial fan project, not affiliated with Gentle
Giant.

## Website

<https://dominicben.github.io/monomoon-translator/>

Drop, choose or paste a picture to translate it. The translator runs in your
browser, so pictures are not uploaded anywhere. The first visit downloads Python
and OpenCV, which can take a little while.

To try changes locally:

```sh
python3 build_site.py
python3 -m http.server -d _site 8000
```

The first build downloads the Python runtime (about 27 MB) and checks every
file against the fingerprints in `build_site.py`.

Each push to `main` runs the tests and then publishes the site.

### Security

- The site is static: there is no server, account or stored data.
- All code is served from the site itself, and a Content Security Policy stops
  the page loading from or sending to other sites.
- Files over 10 MB or 8 megapixels are refused, and a translation is stopped
  after 30 seconds.

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Use

`characters.png` is the key for A to Z (2 rows of 13).

```sh
.venv/bin/python translate.py characters.png message.png
.venv/bin/python translate.py characters.png page1.png page2.png -o translation.txt
.venv/bin/python translate.py characters.png message.png --debug debug/
```

## Try the demo

```sh
.venv/bin/python make_demo.py "HELLO WORLD"
.venv/bin/python translate.py demo/key.png demo/message.png
```

## Tests

```sh
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/python -m mypy   # type check
```

Run them after any change to the detection or matching.

## Picture rules

- The key holds the symbols for A to Z in reading order, in one or more rows.
- Symbols in the key must not touch each other. In messages, touching symbols
  are split where possible. Leave clear space between rows.
- Columns separated by a vertical divider line are read left to right.
- Text must be horizontal and upright (rotation and perspective are not corrected).
- Use plain paper or a plain background, without borders, grid lines or labels.
  The exception is text with a dark outline (yellowish text on a shaded banner,
  or dimmed screenshots), which is detected automatically (at its original size,
  not rescaled).
- Two symbols must differ in shape or size, not only in height on the line.
- If symbols are made of separate side-by-side pieces, space the symbols clearly
  wider apart than the pieces.

## If the result is wrong

Run with `--debug debug/` and look at the boxes.

| Problem | Option |
| --- | --- |
| Words run together / split apart | lower / raise `--space` |
| One symbol split into two lines | raise `--line-gap` |
| Two lines read as one | lower `--line-gap` |
| Dirt detected as symbols | raise `--min-area` |
| Small dots in symbols are missed | lower `--min-area` |
| Too many `?` | lower `--min-score` |
