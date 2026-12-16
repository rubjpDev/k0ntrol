import dataclasses
import re
import subprocess
import sys

import pytest
import yaml

from k0ntrol.config import ConfigError, load_config
from k0ntrol.frontends import theme

DARK_ONLY = {"#5EEAD4", "#A78BFA", "#9CA3AF", "#374151"}


def test_the_light_palette_uses_none_of_the_dark_only_colours():
    assert not DARK_ONLY & {v.upper() for v in theme.PALETTES["light"].values() if isinstance(v, str)}


def test_colorfgbg_light_backgrounds_pick_light():
    assert theme.resolve_theme(None, {"COLORFGBG": "0;15"}) == "light"
    assert theme.resolve_theme(None, {"COLORFGBG": "0;default;7"}) == "light"


def test_without_a_key_or_colorfgbg_the_theme_is_dark():
    assert theme.resolve_theme(None, {}) == "dark"
    assert theme.resolve_theme(None, {"COLORFGBG": "15;0"}) == "dark"


def test_the_configured_theme_beats_colorfgbg():
    assert theme.resolve_theme("dark", {"COLORFGBG": "0;15"}) == "dark"


def test_the_user_config_theme_is_read(tmp_path):
    (tmp_path / ".k0ntrol").mkdir()
    (tmp_path / ".k0ntrol" / "config.yaml").write_text("ui:\n  theme: light\n")
    assert theme.configured_theme(tmp_path) == "light"


def test_a_user_config_without_the_key_has_no_configured_theme(tmp_path):
    (tmp_path / ".k0ntrol").mkdir()
    (tmp_path / ".k0ntrol" / "config.yaml").write_text(yaml.safe_dump({"agents": {}}))
    assert theme.configured_theme(tmp_path) is None
    assert theme.configured_theme(tmp_path / "missing") is None


def load_with_ui(tmp_path, ui):
    (tmp_path / ".k0ntrol").mkdir(exist_ok=True)
    (tmp_path / ".k0ntrol" / "config.yaml").write_text(yaml.safe_dump({"ui": ui}))
    return load_config(tmp_path / "repo", home_dir=tmp_path)


def test_the_ui_theme_key_is_validated(tmp_path):
    assert load_with_ui(tmp_path, {"theme": "light"})["ui"] == {"theme": "light"}
    for bad in ({"theme": "neon"}, {"size": 1}, "light"):
        with pytest.raises(ConfigError, match="ui"):
            load_with_ui(tmp_path, bad)


def test_a_config_without_ui_loads(tmp_path):
    assert "ui" not in load_config(tmp_path, home_dir=tmp_path)


def test_a_light_user_config_paints_the_module_constants(tmp_path):
    (tmp_path / ".k0ntrol").mkdir()
    (tmp_path / ".k0ntrol" / "config.yaml").write_text("ui:\n  theme: light\n")
    code = (
        "from k0ntrol.frontends import theme, banner, diffview, badges;"
        "print(theme.ACCENT, theme.DIM, theme.ROLE)"
    )
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    ).stdout.split()
    assert out[0] == theme.PALETTES["light"]["accent"]
    assert not DARK_ONLY & {value.upper() for value in out}


def test_ascii_text_replaces_glyphs_boxes_and_sgr():
    text = "\x1b[31m⏺ ❯ ⎿ ✓ ✗ · … — ╭─╮│ █▀\x1b[0m café"
    plain = theme.asciify(text)
    assert plain.isascii()
    assert "\x1b" not in plain
    assert plain.startswith("* > - ok x - ... - +-+| ##")


def test_dumb_is_read_from_term():
    assert theme.is_dumb({"TERM": "dumb"})
    assert not theme.is_dumb({"TERM": "xterm"})
    assert not theme.is_dumb({})


def test_ascii_spinner_frames_are_ascii():
    assert all(frame.isascii() for frame in theme.ASCII_SPINNER_FRAMES)


@pytest.fixture
def restore_theme():
    before = theme.ACTIVE
    yield
    theme.apply(before)


def test_applying_a_theme_changes_what_the_next_render_emits(restore_theme):
    from rich.console import Console

    from k0ntrol.frontends.prompt import render_welcome

    def emitted() -> str:
        console = Console(force_terminal=True, color_system="truecolor", width=80, record=True)
        render_welcome(console, version="1", provider="p", cwd="/x", color=True)
        return console.export_text(styles=True)

    theme.apply("dark")
    dark = emitted()
    theme.apply("light")
    light = emitted()

    assert dark != light
    assert theme.ACTIVE == "light"
    assert theme.DIM == theme.PALETTES["light"]["dim"]
    assert theme.GRADIENT_START == theme.GRADIENTS["light"][0]


def test_every_palette_field_is_a_module_name_apply_sets():
    names = {f.name for f in dataclasses.fields(theme.Palette)}
    assert set(theme.PALETTES["dark"]) == set(theme.PALETTES["light"]) == names
    for name in ("dark", "light"):
        theme.apply(name)
        assert all(getattr(theme, n.upper()) == theme.PALETTES[name][n] for n in names)


def test_applying_a_theme_updates_gate_detail_line_styles(restore_theme):
    from k0ntrol.frontends.render import style_detail

    sample = ["diff --git a/x b/x", "+added", "-removed", "## Heading", " M dirty.py"]
    theme.apply("dark")
    dark_styles = [span.style for span in style_detail(sample).spans]
    theme.apply("light")
    light_styles = [span.style for span in style_detail(sample).spans]

    assert dark_styles != light_styles
    assert theme.PALETTES["light"]["ok"] in light_styles
    assert theme.PALETTES["light"]["error"] in light_styles
    assert f"bold {theme.PALETTES['light']['accent']}" in light_styles
    assert theme.PALETTES["light"]["warn"] in light_styles
    assert f"bold {theme.PALETTES['light']['dim']}" in light_styles


def test_applying_a_theme_updates_monochrome_badge_icons(restore_theme):
    from k0ntrol.frontends.badges import badge_block, service_badges

    def icon_styles(vcs: str | None, provider: str | None) -> set[str]:
        rows = badge_block(service_badges(tracker=None, vcs=vcs, provider=provider))
        return {str(span.style) for row in rows[:4] for span in row.spans if span.style}

    for vcs, provider in (("github", None), (None, "ollama"), (None, "openai")):
        theme.apply("dark")
        dark = icon_styles(vcs, provider)
        theme.apply("light")
        light = icon_styles(vcs, provider)
        assert any(theme.PALETTES["dark"]["white"] in s for s in dark)
        assert any(theme.PALETTES["light"]["white"] in s for s in light)
        assert not any(theme.PALETTES["dark"]["white"] in s for s in light)
