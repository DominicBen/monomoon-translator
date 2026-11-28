import sys
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import translate  # noqa: E402

RunCli = Callable[..., str]


@pytest.fixture
def run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> RunCli:
    """Run translate.py with the given arguments and return what it prints."""

    def run(*args: object) -> str:
        monkeypatch.setattr(sys, "argv", ["translate.py", *map(str, args)])
        translate.main()
        return capsys.readouterr().out.rstrip("\n")

    return run
