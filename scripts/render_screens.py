"""Render k0's main terminal screens to one deterministic self-contained HTML file.

Each screen is rendered three ways: dark palette, light palette, and real
``TERM=dumb`` plain-front output (``ui=None`` + ``theme.asciify``). Uses fixed
fake data only: no network, git, or wall clock.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import html
import io
from pathlib import Path
import sys

from rich.console import Console
from rich.terminal_theme import DEFAULT_TERMINAL_THEME, MONOKAI, TerminalTheme
from rich.text import Text

from k0ntrol.events import RunHeader, render_event
from k0ntrol.frontends import theme
from k0ntrol.frontends.badges import service_badges
from k0ntrol.frontends.banner import render_banner
from k0ntrol.frontends.diffview import render_diff
from k0ntrol.frontends.prompt import Prompt, render_welcome
from k0ntrol.frontends.render import (
    LiveRenderer,
    location_line,
    render_gate,
    run_start_line,
)
from k0ntrol.frontends.session import (
    MEM_GROUP_ANSWERS,
    RESUME_ANSWERS,
    _HELP,
    _outcome_text,
    _resume_question,
    _show_pending,
    _show_resume,
    _show_rows,
)
from k0ntrol.frontends.terminal import COMMANDS, Terminal
from k0ntrol.memory.reflect import mem_group_question
from k0ntrol.workflow.run import Outcome, Pending, Unfinished

DEFAULT_WIDTH = 100
WIDE_WIDTH = 124

_SAMPLE_DIFF = """\
diff --git a/src/calc.py b/src/calc.py
index 1111111..2222222 100644
--- a/src/calc.py
+++ b/src/calc.py
@@ -1,4 +1,5 @@
 def total(items: list[int]) -> int:
-    return sum(items)
+    if not items:
+        return 0
+    return sum(items)
 # end
"""

_RUN_EVENT = {
    "kind": "run_start",
    "run_kind": "implement",
    **RunHeader(
        work_item="#42",
        title="Add deterministic PR screen snapshots",
        branch="k0/42-pr-screen-snapshots",
        worktree="/workspace/k0ntrol-wt",
    ).fields(),
}

_GATE_DETAIL = (
    "diff --git a/src/calc.py b/src/calc.py\n"
    "-    return sum(items)\n"
    "+    return sum(items) if items else 0\n"
    "## Checks\n"
    " M src/calc.py\n"
)

_GATE_PENDING = Pending(
    run="run-001",
    gate="review",
    question="Approve this change?",
    answers=("ok", "redo", "plan"),
    detail=_GATE_DETAIL,
    diff=_SAMPLE_DIFF,
    effect="Approve: marks pull request #42 ready for review on GitHub",
)

_UNFINISHED = Unfinished(run="run-001", node="implementer")

_MEM_ITEMS = [
    {"id": 1, "body": "Run uv sync inside fresh worktrees before pytest"},
    {"id": 2, "body": "Keep cognitive complexity at or below 6 per function"},
]

_OUTCOME = Outcome(
    run="run-001",
    outcome="done",
    ms=252_000,
    agent_runs={"implementer": 2, "reviewer": 2},
    validator_reds=1,
    model_calls=19,
    branch="k0/42-pr-screen-snapshots",
    change_url="https://github.com/rubjpDev/k0ntrol/pull/42",
    published=(
        ("43", "https://github.com/rubjpDev/k0ntrol/issues/43"),
        ("44", "https://github.com/rubjpDev/k0ntrol/issues/44"),
    ),
)

_STATUS_ROWS = [
    ("cwd", "/workspace/k0ntrol"),
    ("vcs", "github (rubjpDev)"),
    ("tracker", "github"),
    ("test_cmd", "uv run pytest -q"),
    ("implementer", "anthropic / claude-sonnet-4 · effort=high"),
    ("reviewer", "openai / gpt-5 · effort=medium"),
]


@dataclass(frozen=True)
class Screen:
    slug: str
    title: str
    render_rich: Callable[[Console], None]
    render_dumb: Callable[[], str]
    width: int = DEFAULT_WIDTH


def _welcome_rich(console: Console) -> None:
    badges = service_badges(tracker="github", vcs="github", provider="anthropic")
    render_welcome(
        console,
        version="0.1.2",
        provider="anthropic",
        cwd="/workspace/k0ntrol",
        color=True,
        badges=badges,
        width=console.width,
    )
    console.print()
    Prompt(console, commands=COMMANDS, tty=False).help_table()


def _welcome_dumb() -> str:
    banner = render_banner(
        version="0.1.2",
        provider="anthropic",
        cwd="/workspace/k0ntrol",
        color=False,
    )
    return theme.asciify(f"{banner}\n{_HELP}")


def _run_header_rich(console: Console) -> None:
    console.print(run_start_line(_RUN_EVENT, console.width))
    location = location_line(_RUN_EVENT)
    if location is not None:
        console.print(location)


def _run_header_dumb() -> str:
    return theme.asciify(render_event(_RUN_EVENT) or "")


def _gate_rich(console: Console) -> None:
    render_gate(
        console,
        gate=_GATE_PENDING.gate,
        question=_GATE_PENDING.question,
        detail=_GATE_PENDING.detail,
        diff=_GATE_PENDING.diff,
        effect=_GATE_PENDING.effect,
    )


def _gate_dumb() -> str:
    lines: list[str] = []
    _show_pending(_GATE_PENDING, lines.append)
    return theme.asciify("\n".join(lines))


def _print_options(console: Console, question: str, options: list[tuple[str, str]]) -> None:
    console.print(Text(question, style="bold"))
    for idx, (_, label) in enumerate(options):
        marker = f"{theme.POINTER} " if idx == 0 else "  "
        style = theme.ACCENT if idx == 0 else ""
        console.print(Text(f"{marker}{idx + 1}. {label}", style=style))


def _resume_rich(console: Console) -> None:
    question = _resume_question("/implement #42", _UNFINISHED)
    _print_options(console, question, list(RESUME_ANSWERS))


def _resume_dumb() -> str:
    lines: list[str] = []
    _show_resume("/implement #42", _UNFINISHED, lines.append)
    return theme.asciify("\n".join(lines))


def _mem_group_rich(console: Console) -> None:
    _print_options(console, mem_group_question(_MEM_ITEMS), MEM_GROUP_ANSWERS)


def _mem_group_dumb() -> str:
    return theme.asciify(f"{mem_group_question(_MEM_ITEMS)}\nall, none or some")


def _done_rich(console: Console) -> None:
    console.print(Text(_outcome_text(_OUTCOME), style=theme.OK))


def _done_dumb() -> str:
    return theme.asciify(_outcome_text(_OUTCOME))


def _status_rich(console: Console) -> None:
    prompt = Prompt(console, commands=COMMANDS, tty=False)
    terminal = Terminal(console, prompt, LiveRenderer(console, spinner=False))
    terminal.status(_STATUS_ROWS)


def _status_dumb() -> str:
    lines: list[str] = []
    _show_rows(lines.append, _STATUS_ROWS)
    return theme.asciify("\n".join(lines))


def _diff_rich(console: Console) -> None:
    console.print(render_diff(_SAMPLE_DIFF))


def _diff_dumb() -> str:
    return theme.asciify(_SAMPLE_DIFF.rstrip("\n"))


SCREENS: tuple[Screen, ...] = (
    Screen("welcome", "Welcome banner & shortcuts (?)", _welcome_rich, _welcome_dumb),
    Screen("run-header", "Run header & location line", _run_header_rich, _run_header_dumb),
    Screen("gate", "Gate panel, styled detail, diff & pause hint", _gate_rich, _gate_dumb),
    Screen("resume", "Resume prompt", _resume_rich, _resume_dumb),
    Screen("mem-group", "Grouped Mem.md proposal picker", _mem_group_rich, _mem_group_dumb),
    Screen("done", "Done line with PR URL & published issues", _done_rich, _done_dumb),
    Screen("status", "/status rows", _status_rich, _status_dumb),
    Screen("diff-narrow", "Diff view — narrow (100 cols, unified)", _diff_rich, _diff_dumb, width=DEFAULT_WIDTH),
    Screen("diff-wide", "Diff view — wide (124 cols, side by side)", _diff_rich, _diff_dumb, width=WIDE_WIDTH),
)


def _export_rich(
    render_fn: Callable[[Console], None],
    *,
    palette: str,
    terminal_theme: TerminalTheme,
    width: int,
) -> str:
    theme.apply(palette)
    console = Console(
        file=io.StringIO(),
        record=True,
        width=width,
        force_terminal=True,
        color_system="truecolor",
        highlight=False,
    )
    render_fn(console)
    return console.export_html(
        inline_styles=True,
        theme=terminal_theme,
        code_format="{code}",
    )


def _render_section(screen: Screen) -> str:
    dark_html = _export_rich(screen.render_rich, palette="dark", terminal_theme=MONOKAI, width=screen.width)
    light_html = _export_rich(
        screen.render_rich,
        palette="light",
        terminal_theme=DEFAULT_TERMINAL_THEME,
        width=screen.width,
    )
    dumb_html = html.escape(screen.render_dumb())
    return (
        f'<section class="screen" data-screen="{html.escape(screen.slug)}">\n'
        f"  <h2>{html.escape(screen.title)}</h2>\n"
        f'  <div class="panes">\n'
        f'    <div class="pane-wrap"><h3>Dark</h3><pre class="pane pane-dark">{dark_html}</pre></div>\n'
        f'    <div class="pane-wrap"><h3>Light</h3><pre class="pane pane-light">{light_html}</pre></div>\n'
        f'    <div class="pane-wrap"><h3>TERM=dumb (plain)</h3><pre class="pane pane-dumb">{dumb_html}</pre></div>\n'
        f"  </div>\n"
        f"</section>"
    )


_CSS = """\
:root {
  color-scheme: light dark;
  --bg: #f6f8fa; --fg: #1f2328; --muted: #59636e; --border: #d0d7de; --card: #ffffff;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #010409; --fg: #e6edf3; --muted: #8b949e; --border: #30363d; --card: #0d1117; }
}
body { margin: 0; padding: 20px; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, sans-serif; }
header { max-width: 1400px; margin: 0 auto 20px; }
header p { color: var(--muted); margin: 4px 0 0; }
.screen { max-width: 1400px; margin: 0 auto 24px; padding: 16px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; }
.screen h2 { margin: 0 0 12px; font-size: 16px; }
.panes { display: grid; gap: 12px; }
.pane-wrap h3 { margin: 0 0 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
.pane { margin: 0; padding: 12px; border-radius: 8px; overflow-x: auto; font: 12.5px/1.4 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; border: 1px solid var(--border); }
.pane-dark { background: #0c0c0c; color: #d9d9d9; }
.pane-light { background: #ffffff; color: #000000; }
.pane-dumb { background: #f6f8fa; color: #1f2328; }
"""


def build_html() -> str:
    """Build the complete self-contained HTML page for all k0 screens."""
    before = theme.ACTIVE
    try:
        sections = "\n".join(_render_section(screen) for screen in SCREENS)
    finally:
        theme.apply(before)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "  <title>k0ntrol terminal screens</title>\n"
        f"  <style>\n{_CSS}  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <header>\n"
        "    <h1>k0ntrol terminal screens</h1>\n"
        "    <p>Deterministic snapshots across dark palette, light palette, and TERM=dumb plain frontend.</p>\n"
        "  </header>\n"
        f"{sections}\n"
        "</body>\n"
        "</html>\n"
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: render_screens.py <output.html>", file=sys.stderr)
        return 2
    output = Path(args[0])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build_html(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
