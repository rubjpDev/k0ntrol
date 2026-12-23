"""The terminal look: one palette and glyph set every frontend shares.

Modelled on Claude Code's terminal UI: a bullet per action, an elbow for
its result, a spinner while an agent works, a pointer for the selected
option. Colours are rich style strings.

The palette follows ``ui.theme`` in the user config (``dark`` or ``light``),
else ``COLORFGBG``, else dark; it is read when this module loads, and ``apply`` switches it
later (frontends read ``theme.ACCENT`` etc. at render time, never a copy).
"""

import os
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Palette:
    """One value per colour name; the field list is the only list of names."""

    accent: str  # violet: bullets, pointer, active option
    brand: str  # teal: the k0 logo's start colour, prompts
    dim: str  # grey: secondary text, hints, timings
    border: str  # panels, rules
    ok: str  # green: success, approvals, added lines
    error: str  # red: failures, denials, removed lines
    warn: str  # amber: limits, warnings, pauses
    role: str  # badge role labels
    white: str  # badge icons drawn in white
    chip: str  # a plain provider chip


DARK = Palette(
    accent="#A78BFA",
    brand="#5EEAD4",
    dim="#9CA3AF",
    border="#374151",
    ok="#4ADE80",
    error="#F87171",
    warn="#FBBF24",
    role="#6B7280",
    white="#E5E7EB",
    chip="#9CA3AF",
)
# Darker shades of the same hues, for a light terminal background.
LIGHT = Palette(
    accent="#6D28D9",
    brand="#0F766E",
    dim="#4B5563",
    border="#6B7280",
    ok="#15803D",
    error="#B91C1C",
    warn="#B45309",
    role="#4B5563",
    white="#1F2937",
    chip="#4B5563",
)
PALETTES: dict[str, dict[str, str]] = {"dark": asdict(DARK), "light": asdict(LIGHT)}


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    return int(hex_colour[1:3], 16), int(hex_colour[3:5], 16), int(hex_colour[5:7], 16)


# The logo's left-to-right colour ramp (brand to accent), as RGB channels.
GRADIENTS = {
    name: (_rgb(palette["brand"]), _rgb(palette["accent"])) for name, palette in PALETTES.items()
}
_LIGHT_BACKGROUNDS = ("7", "15")  # COLORFGBG background indices of a light terminal


def background_from_env(environ: Mapping[str, str]) -> str:
    """``light`` when ``COLORFGBG`` ("fg;bg") names a light background."""
    background = environ.get("COLORFGBG", "").rsplit(";", 1)[-1]
    return "light" if background in _LIGHT_BACKGROUNDS else "dark"


def resolve_theme(configured: object, environ: Mapping[str, str]) -> str:
    """The configured theme, else the one ``COLORFGBG`` hints at, else dark."""
    if configured in PALETTES:
        return str(configured)
    return background_from_env(environ)


def configured_theme(home: Path) -> str | None:
    """``ui.theme`` from the user config; None when unset or unreadable."""
    try:
        data = yaml.safe_load((home / ".k0ntrol" / "config.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return None
    ui = data.get("ui") if isinstance(data, dict) else None
    return ui.get("theme") if isinstance(ui, dict) else None


def _home() -> Path:
    try:
        return Path.home()
    except RuntimeError:
        return Path("/nonexistent")


ACTIVE = "dark"
# One declaration per Palette field, so type checkers and editors see the names.
ACCENT = BRAND = DIM = BORDER = OK = ERROR = WARN = ROLE = WHITE = CHIP = ""
GRADIENT_START: tuple[int, int, int] = (0, 0, 0)
GRADIENT_END: tuple[int, int, int] = (0, 0, 0)


def apply(name: str) -> None:
    """Switch the active palette; callers read ``theme.ACCENT`` etc. when they render."""
    palette = PALETTES[name]
    state = globals()
    state["ACTIVE"] = name
    for key, value in palette.items():
        state[key.upper()] = value
    state["GRADIENT_START"], state["GRADIENT_END"] = GRADIENTS[name]


def colour(name: str) -> str:
    """A palette key such as ``brand`` as its active colour; any other string as is."""
    return PALETTES[ACTIVE].get(name, name)


apply(resolve_theme(configured_theme(_home()), os.environ))

BULLET = "⏺"  # one action or message
ELBOW = "⎿"  # the result under an action
POINTER = "❯"  # the selected option, the input prompt
CHECK = "✓"
CROSS = "✗"
SPINNER_FRAMES = ("·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢")

# Workflow agents show in capitals, helpers in lower case (GLOSSARY).
AGENTS = ("planner", "researcher", "implementer", "reviewer", "codebase-info")

ASCII_SPINNER_FRAMES = ("-", "\\", "|", "/")

# What `TERM=dumb` shows instead of the glyphs, box art and block art.
_ASCII = {
    BULLET: "*", POINTER: ">", ELBOW: "-", CHECK: "ok", CROSS: "x",
    "›": ">", "·": "-", "…": "...", "—": "-", "–": "-", "×": "x",
}
_ASCII_ART = {
    **dict.fromkeys("─━┄┈", "-"), **dict.fromkeys("│┃", "|"),
    **dict.fromkeys("╭╮╰╯┌┐└┘├┤┬┴┼", "+"), **dict.fromkeys("▀▄█▌▐▘▗▖▙▛▜▟▝▞▚", "#"),
}
_ASCII_TABLE = str.maketrans({**_ASCII, **_ASCII_ART})
_SGR = re.compile(r"\x1b\[[0-9;]*m")


def is_dumb(environ: Mapping[str, str]) -> bool:
    return environ.get("TERM") == "dumb"


def asciify(text: str) -> str:
    """``text`` as plain ASCII: no colour codes, glyphs, box or block art."""
    plain = _SGR.sub("", text).translate(_ASCII_TABLE)
    return unicodedata.normalize("NFKD", plain).encode("ascii", "ignore").decode("ascii")
