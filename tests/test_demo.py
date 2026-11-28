"""Regression test with a randomly generated alphabet on light paper."""

import sys
from pathlib import Path

import pytest

import make_demo
from conftest import RunCli


def test_random_alphabet(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    run_cli: RunCli,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "argv", ["make_demo.py", "--out", str(tmp_path)])
    make_demo.main()
    capsys.readouterr()  # discard what make_demo printed
    debug: Path = tmp_path / "debug"

    output: str = run_cli(tmp_path / "key.png", tmp_path / "message.png", "--debug", debug)

    assert output == ("THE QUICK BROWN FOX\nJUMPS OVER THE LAZY DOG")
    assert (debug / "key_debug.png").is_file()
    assert (debug / "message_debug.png").is_file()
