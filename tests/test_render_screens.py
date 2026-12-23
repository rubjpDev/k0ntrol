"""Tests for scripts/render_screens.py: deterministic PR screen snapshots."""

import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "render_screens.py"

EXPECTED_SCREENS = (
    "welcome",
    "run-header",
    "gate",
    "resume",
    "mem-group",
    "done",
    "status",
    "diff-narrow",
    "diff-wide",
)


def _render(out: Path) -> str:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return out.read_text(encoding="utf-8")


def test_renders_every_screen_without_ansi_escapes(tmp_path: Path) -> None:
    doc = _render(tmp_path / "screens.html")
    assert doc.lstrip().lower().startswith("<!doctype html>")
    assert "\x1b" not in doc
    found = re.findall(r'<section[^>]*data-screen="([^"]+)"', doc)
    assert found == list(EXPECTED_SCREENS)


def test_output_is_deterministic(tmp_path: Path) -> None:
    first = _render(tmp_path / "one.html")
    second = _render(tmp_path / "two.html")
    assert first == second


def test_dark_and_light_panes_use_distinct_palettes_and_backgrounds(tmp_path: Path) -> None:
    doc = _render(tmp_path / "screens.html")
    dark_panes = re.findall(r'<pre class="pane pane-dark"[^>]*>(.*?)</pre>', doc, re.S)
    light_panes = re.findall(r'<pre class="pane pane-light"[^>]*>(.*?)</pre>', doc, re.S)
    assert len(dark_panes) == len(EXPECTED_SCREENS)
    assert len(light_panes) == len(EXPECTED_SCREENS)

    dark_joined = "\n".join(dark_panes).lower()
    light_joined = "\n".join(light_panes).lower()
    assert "#a78bfa" in dark_joined
    assert "#6d28d9" in light_joined
    assert "#1f2937" in light_joined
    assert dark_joined != light_joined


def test_dumb_panes_are_pure_ascii_from_plain_frontend(tmp_path: Path) -> None:
    doc = _render(tmp_path / "screens.html")
    dumb_panes = re.findall(r'<pre class="pane pane-dumb"[^>]*>(.*?)</pre>', doc, re.S)
    assert len(dumb_panes) == len(EXPECTED_SCREENS)

    plain_text = "\n".join(html.unescape(pane) for pane in dumb_panes)
    assert plain_text.isascii()
    assert "commands: /codebase-info," in plain_text
    assert "resume /implement #42 where it stopped: writing the code? [y/n]" in plain_text
    assert "all, none or some" in plain_text
