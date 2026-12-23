"""The terminal front: gates as an option picker, answers behind a bullet,
and the session driving it instead of plain lines."""

import io

import pytest

from langchain_core.messages import AIMessage
from rich.console import Console

from fakes import FakeChatModel, cfg_with

from k0ntrol.frontends.prompt import Prompt
from k0ntrol.frontends.render import LiveRenderer
from k0ntrol.frontends.session import run_session
from k0ntrol.frontends.terminal import COMMANDS, Terminal, gate_options, line_style
from k0ntrol.workflow import Outcome, Pending


def terminal(answers):
    """A Terminal on a recorded console, answering prompts from ``answers``."""
    console = Console(file=io.StringIO(), record=True, width=100, color_system=None)
    replies = iter(answers)
    prompt = Prompt(console, commands=COMMANDS, tty=False, read_input=lambda _: next(replies))
    return Terminal(console, prompt, LiveRenderer(console, spinner=False)), console


def pending(gate="spec", answers=("ok", "redo")):
    return Pending(
        run="r1", gate=gate, question="approve this agent brief?",
        answers=answers, detail="## Agent Brief\n\n**Title:** Calc",
    )


def test_known_gates_get_plain_word_options():
    assert gate_options("review", ("ok", "redo", "plan"))[2] == (
        "plan", "Send back to planning with feedback"
    )
    assert gate_options("custom", ("a", "b")) == [("a", "a"), ("b", "b")]


def test_a_gate_shows_its_panel_and_returns_the_picked_key():
    ui, console = terminal(["1"])

    assert ui.gate(pending()) == "ok"
    text = console.export_text()
    assert "Spec gate" in text and "Calc" in text
    assert "approve this agent brief?" in text


def test_redo_asks_for_feedback_and_sends_it_with_the_answer():
    ui, _ = terminal(["2", "cover the empty string"])

    assert ui.gate(pending()) == "redo cover the empty string"


def test_a_streamed_answer_sits_behind_a_bullet_and_ends_its_line():
    ui, console = terminal([])

    ui.stream("  forty ")
    ui.stream("two")
    ui.line("done")

    assert "⏺ forty two\ndone" in console.export_text()


def test_the_session_asks_gates_and_reports_through_the_ui(tmp_path):
    ui, console = terminal(["/implement add calc", "1", "/status", "/quit"])
    pending_gate = pending()

    def fake_resume(run, answer, **kwargs):
        assert answer == "ok"
        return Outcome(run="r1", outcome="done")

    code = run_session(
        lambda: "unused", print, root=tmp_path,
        config={"tracker": "github", "agents": {"implementer": {"provider": "bedrock", "model": "m"}}},
        start=lambda *a, **k: pending_gate, resume=fake_resume, ui=ui,
    )

    assert code == 0
    text = console.export_text()
    assert "Spec gate" in text
    assert "bedrock/m" in text  # /status
    assert "vcs          github" in text  # a missing vcs reads as github
    assert "run done" not in text  # the renderer reports the outcome, not the session


def _reflect_model(**environment):
    model = FakeChatModel(messages=[AIMessage(content="", tool_calls=[{
        "name": "reflect",
        "args": {"facts": [], "mem": [], "environment": environment},
        "id": "reflect-1",
    }])])
    cfg = cfg_with(helpers={"reflect": {"provider": "anthropic", "model": "m"}})
    return cfg, lambda *a, **kw: model


def test_a_stuck_run_shows_read_only_environment_proposals_even_at_quit(tmp_path):
    ui, console = terminal(["/implement fix calc", "/quit"])
    cfg, init = _reflect_model(
        gate=["Check generated files in CI."],
        rule=["Prefer decimal arithmetic for currency."],
        hint=["Start at calc/dispatch.py for operation routing."],
        unknown=["Do not show this."],
    )
    files = {
        ".k0-mem/config.yaml": "gates: []\n",
        ".k0-mem/General_mem/Rules.md": "# Rules\n",
        "AGENTS.md": "# Navigation\n",
    }
    for name, contents in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    code = run_session(
        lambda: "unused", print, root=tmp_path, config=cfg, init=init, ui=ui,
        start=lambda *a, **kw: Outcome(run="r1", outcome="stuck", reason="max_attempts"),
    )

    assert code == 0
    text = console.export_text()
    assert "Environment proposals (not applied):" in text
    assert "[gate] Check generated files in CI." in text
    assert "[rule] Prefer decimal arithmetic for currency." in text
    assert "[hint] Start at calc/dispatch.py for operation routing." in text
    assert "Do not show this." not in text
    assert {name: (tmp_path / name).read_text() for name in files} == files
    (transcript,) = (tmp_path / ".k0-mem" / "sessions").glob("*.txt")
    assert "Check generated files in CI." not in transcript.read_text()


def test_failures_read_red_and_pauses_amber():
    assert line_style("run r1 failed: git checkout failed") == "#F87171"
    assert line_style("run paused · run the same command again to resume it") == "#FBBF24"
    assert line_style("saving session memory…") == ""


def test_the_resume_right_after_a_gate_answer_is_not_shown():
    ui, console = terminal(["1"])
    resumed = {"kind": "run_start", "run_kind": "implement", "branch": "k0/1-x", "resumed": True}

    ui.gate(pending())
    ui.event(resumed)
    ui.event(resumed)  # a real resume later on is shown

    assert console.export_text().count("k0/1-x") == 1


def test_first_run_is_a_git_repo_without_config_and_a_machine_without_models(tmp_path):
    from k0ntrol.frontends.terminal import needs_project_setup, needs_provider_setup

    repo, home = tmp_path / "repo", tmp_path / "home"
    (repo / ".git").mkdir(parents=True)
    assert needs_project_setup(repo)
    (repo / ".k0-mem").mkdir()
    (repo / ".k0-mem" / "config.yaml").write_text("tracker: github\n")
    assert not needs_project_setup(repo)
    assert not needs_project_setup(tmp_path / "not-a-repo")

    assert needs_provider_setup(home)
    user = home / ".k0ntrol" / "config.yaml"
    user.parent.mkdir(parents=True)
    user.write_text("max_attempts: 3\n")
    assert needs_provider_setup(home)
    user.write_text("agents:\n  planner: {provider: ollama, model: m}\n")
    assert not needs_provider_setup(home)
    user.write_text("agents: [\n")
    assert not needs_provider_setup(home)  # the loader reports bad YAML


def test_config_command_reruns_the_project_setup_and_reloads(tmp_path, monkeypatch):
    import subprocess

    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=tmp_path, check=True)
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "pytest"\n')
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    ui, console = terminal(["/config", "2", "1", "1", "1", "1", "/quit"])
    config = {"agents": {}}

    run_session(lambda: "unused", print, root=tmp_path, config=config, ui=ui)

    saved = (tmp_path / ".k0-mem" / "config.yaml").read_text()
    assert "tracker: github" in saved and "uv run pytest -q" in saved
    assert "vcs: github" in saved
    assert config["tracker"] == "github"  # reloaded in place for the next run


def test_short_path_uses_tilde_and_cuts_from_the_left():
    from k0ntrol.frontends.terminal import short_path

    assert short_path("/Users/me/code/k0", 60, home="/Users/me") == "~/code/k0"
    assert short_path("/srv/a/very/long/path/to/repo", 12, home="/Users/me") == "…ath/to/repo"


def test_session_stats_sum_tokens_and_estimate_cost():
    from k0ntrol.frontends.terminal import SessionStats

    now = [0.0]
    stats = SessionStats(clock=lambda: now[0])
    stats.add({"kind": "model", "provider": "amazon_bedrock", "model": "qwen.qwen3-next-80b-a3b",
               "tokens_in": 1_000_000, "tokens_out": 100_000})
    stats.add({"kind": "tool", "tool": "read_file"})
    now[0] = 125

    assert stats.summary() == ["2m 5s elapsed", "↑ 1M ↓ 100k", "≈ $0.27"]
    stats.add({"kind": "model", "provider": "anthropic", "model": "claude-opus-5-5",
               "tokens_in": 10, "tokens_out": 10})
    assert stats.summary()[-1] == "≈ $0.27+"  # one call had no known price


def test_local_models_cost_nothing():
    from k0ntrol.pricing import estimate_cost

    for provider in ("ollama", "lmstudio", "mlx"):
        assert estimate_cost(provider, "gpt-oss:20b", 5_000, 500) == 0.0
    assert estimate_cost("anthropic", "unknown", 5_000, 500) is None


@pytest.mark.parametrize(
    "model, dollars",
    [
        ("gemini-4-hydrogen", 9.00),
        ("gemini-helium", 9.00),
        ("gemini-4-neon", 18.00),
        ("gemini-4-carbon", 24.00),
        ("gemini-3.5-flash-lite", 2.80),
    ],
)
def test_gemini_models_are_priced(model, dollars):
    """A million tokens each way, at Google's published prices (#242)."""
    from k0ntrol.pricing import estimate_cost

    assert estimate_cost("google_genai", model, 1_000_000, 1_000_000) == pytest.approx(dollars)


def test_plain_text_chats_with_memory_and_a_bare_issue_number_works_it(tmp_path):
    asked, worked = [], []
    ui, _ = terminal(["what does slugify do?", "and where is it tested?", "#12", "/quit"])

    def fake_ask(question, **kwargs):
        asked.append((question, kwargs["history"]))
        kwargs["on_text"]("it makes slugs")
        return object()

    run_session(
        lambda: "unused", print, root=tmp_path, config={"agents": {}}, ui=ui,
        ask=fake_ask, start=lambda kind, task, **k: worked.append((kind, task)),
    )

    assert asked[0] == ("what does slugify do?", "")
    assert "Q: what does slugify do?\nA: it makes slugs" in asked[1][1]
    assert worked == [("implement", "#12")]


def test_small_costs_keep_four_decimals_and_each_question_reprints_its_agent():
    from k0ntrol.frontends.terminal import format_cost

    assert format_cost(0.0012) == "$0.0012"
    assert format_cost(0.27) == "$0.27"
    ui, console = terminal(["first?", "second?"])
    codebase_info = {"kind": "tool", "agent": "codebase-info", "tool": "grep", "ok": True}
    for _ in range(2):
        ui.read()
        ui.event(codebase_info)
    assert console.export_text().count("CODEBASE-INFO") == 2


def test_the_mode_turns_plain_text_into_its_command():
    from k0ntrol.frontends.terminal import as_command

    assert as_command("codebase-info", "what is x?") == "what is x?"
    assert as_command("story-refinement", "add is_even") == "/story-refinement add is_even"
    assert as_command("implement", "/status") == "/status"
    assert as_command("story-refinement", "/implement fix the slug") == "/implement fix the slug"


def test_with_an_editor_the_prompt_is_the_box(tmp_path):
    from k0ntrol.frontends.editor import LineEditor

    keys = iter(list("hola") + ["shift_tab", "enter"])
    console = Console(file=io.StringIO(), record=True, width=80, color_system=None)
    editor = LineEditor(console.file, read_key=lambda: next(keys), commands=COMMANDS,
                        width=lambda: 80, color=False)
    prompt = Prompt(console, commands=COMMANDS, tty=False, read_input=lambda _: "")
    ui = Terminal(console, prompt, LiveRenderer(console, spinner=False), editor=editor)

    assert ui.read() == "/product-research hola"
    assert "shift+tab mode" in ui.status_line()


def test_a_gate_with_a_diff_draws_it_below_the_panel():
    ui, console = terminal(["1"])
    diff = "diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-x = 41\n+x = 42\n"
    gate = Pending(run="r1", gate="review", question="approve?", answers=("ok",),
                   detail="PR 7\n\n## Review\n\nfine", diff=diff)

    ui.gate(gate)

    text = console.export_text()
    assert text.index("Review gate") < text.index("calc.py +1 -1")
    assert "x = 41" in text and "x = 42" in text


def test_status_keeps_a_long_path_on_one_line_cut_from_the_left():
    ui, console = terminal([])
    ui.status([("cwd", "/home/" + "x" * 200 + "/repo"), ("vcs", "github")])
    rows = [row.rstrip() for row in console.export_text().splitlines() if row.strip()]
    assert len(rows) == 2
    assert rows[0].startswith("  cwd  …") and rows[0].endswith("/repo")


def test_status_rows_show_the_route_and_the_effort_sent():
    from pathlib import Path

    from fakes import recording_init
    from k0ntrol.frontends.session import _status_rows

    init = recording_init([], profiles={"any": {"reasoning_effort_levels": ["high"]}})
    config = {"agents": {"planner": {"provider": "anthropic", "model": "m", "effort": "high"},
                         "codebase-info": {"provider": "ollama", "model": "h"}}}
    rows = dict(_status_rows(config, Path("/r"), init))
    assert rows["planner"] == "anthropic/m · provider default · effort high"
    assert rows["codebase-info"] == "ollama/h · http://localhost:11434 · effort none"


def test_welcome_draws_the_project_service_badges_at_the_terminal_width():
    console = Console(file=io.StringIO(), record=True, width=120, height=30, color_system="truecolor", force_terminal=True)
    prompt = Prompt(console, commands=COMMANDS, tty=False, read_input=lambda _: "")
    ui = Terminal(console, prompt, LiveRenderer(console, spinner=False))

    ui.welcome(version="0.1.0", provider="anthropic", cwd="/w", vcs="github", tracker="linear")

    text = console.export_text()
    assert "Linear" in text and "GitHub" in text and "Anthropic" in text
    assert "issues" in text and "code" in text and "models" in text


def test_the_session_hands_the_project_services_to_the_welcome(tmp_path):
    seen = {}

    class UI:
        def __getattr__(self, name):
            return lambda *a, **k: None

        def welcome(self, **kwargs):
            seen.update(kwargs)

        def read(self):
            return "/quit"

    run_session(lambda: "/quit", lambda line: None, root=tmp_path, ui=UI(),
                config={"vcs": "github", "tracker": "github", "agents": {}})
    assert seen["vcs"] == "github" and seen["tracker"] == "github"


def test_the_new_modes_turn_plain_text_and_refs_into_their_command():
    from k0ntrol.frontends.terminal import as_command

    assert as_command("story-refinement", "add billing") == "/story-refinement add billing"
    assert as_command("implement", "add is_even") == "/implement add is_even"
    assert as_command("story-refinement", "#12") == "/story-refinement #12"
    assert as_command("implement", "#12") == "/implement #12"
    assert as_command("codebase-info", "#12") == "#12"
    assert as_command("story-refinement", "/product-research why") == "/product-research why"


def test_shift_tab_cycles_the_four_modes_and_the_box_shows_them():
    from k0ntrol.frontends.editor import LineEditor

    keys = iter([key for text in "abcd" for key in ("shift_tab", text, "enter")])
    console = Console(file=io.StringIO(), record=True, width=80, color_system=None)
    editor = LineEditor(console.file, read_key=lambda: next(keys), commands=COMMANDS,
                        width=lambda: 80, color=False)
    prompt = Prompt(console, commands=COMMANDS, tty=False, read_input=lambda _: "")
    ui = Terminal(console, prompt, LiveRenderer(console, spinner=False), editor=editor)

    assert [ui.read() for _ in range(4)] == [
        "/product-research a", "/story-refinement b", "/implement c", "d"
    ]
    drawn = console.file.getvalue()
    for mode in ("codebase-info", "product-research", "story-refinement", "implement"):
        assert f"╭─ {mode} " in drawn


def test_completion_and_help_cover_the_new_commands():
    from k0ntrol.frontends.prompt import complete_command

    assert complete_command("/co", COMMANDS) == ["/codebase-info", "/config"]
    assert complete_command("/pr", COMMANDS) == ["/product-research"]
    assert complete_command("/sto", COMMANDS) == ["/story-refinement"]
    for alias in ("/ask", "/research", "/plan"):  # they work, unlisted (#244)
        assert complete_command(alias, COMMANDS) == []
    assert complete_command("/tr", COMMANDS) == ["/triage"]


@pytest.mark.parametrize(
    ("gate", "answers", "labels"),
    [
        ("spec", ("ok", "redo"), ["Approve the spec", "Send back with feedback"]),
        ("ticket", ("ok", "redo"), ["Approve: publish the tickets", "Recut them with feedback"]),
        ("seam", ("ok", "redo"), ["Approve the seams", "Send back to IMPLEMENTER with feedback"]),
        ("outcome", ("ok", "redo"), ["Apply the triage outcome", "Redraft it with feedback"]),
        ("question_limit", ("end", "handoff", "continue"),
         ["End the plan as is", "Hand off the open questions to /product-research", "Continue for 10 more"]),
        ("question_limit", ("end", "continue"), ["End the plan as is", "Continue for 10 more"]),
        ("review", ("ok", "redo", "plan"),
         ["Approve: mark the change ready", "Send back to IMPLEMENTER with feedback",
          "Send back to planning with feedback"]),
    ],
)
def test_each_gate_shows_its_own_options(gate, answers, labels):
    options = gate_options(gate, answers)
    assert [key for key, _ in options] == list(answers)
    assert [label for _, label in options] == labels


@pytest.mark.parametrize(
    ("gate", "label"),
    [("round", "ok accepts every recommendation, or answer as 1 <answer>, 2 <answer>"),
     ("decision", "#7: which queue? — type the decision")],
)
def test_a_free_text_gate_asks_for_a_line_instead_of_a_picker(gate, label):
    labels = []
    console = Console(file=io.StringIO(), record=True, width=100, color_system=None)

    def read_input(prompt_text):
        labels.append(prompt_text)
        return "1 yes, 2 no"

    prompt = Prompt(console, commands=COMMANDS, tty=False, read_input=read_input)
    ui = Terminal(console, prompt, LiveRenderer(console, spinner=False))

    question = "#7: which queue? — type the decision" if gate == "decision" else "q?"
    answer = ui.gate(Pending(run="r1", gate=gate, question=question, answers=(), detail="1. a?"))

    assert answer == "1 yes, 2 no"
    assert labels == [f"{label} › "]


def test_an_answer_streams_as_one_block_across_its_model_calls():
    """A model or tool event inside the answer does not start a new ⏺ (#205)."""
    ui, console = terminal([])
    ui.stream("The answer is ")
    ui.event({"kind": "model", "agent": "codebase-info", "ok": True})
    ui.event({"kind": "tool", "agent": "codebase-info", "tool": "read_file", "ok": True})
    ui.stream("forty-two.")
    text = console.export_text()
    assert text.count("⏺") == 1
    assert "The answer is forty-two." in text


def test_no_color_turns_every_colour_off_on_a_real_terminal(monkeypatch):
    from rich.text import Text

    from k0ntrol.frontends.terminal import terminal_console

    class Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm-256color")
    out = Tty()
    console = terminal_console(out)
    console.print(Text("x", style="red"))
    assert console.color_system is None
    assert "\x1b[" not in out.getvalue()


def test_the_resume_prompt_names_the_work_and_the_step_not_the_run_id(tmp_path):
    from k0ntrol.workflow import Unfinished

    ui, console = terminal(["/implement #7", "y", "/quit"])
    asked = []
    ask = ui.confirm
    ui.confirm = lambda question, options=None: asked.append((question, options)) or ask(question, options)
    unfinished = Unfinished(run="r1", node="review_gate")

    run_session(
        lambda: "unused", print, root=tmp_path, config={"agents": {}},
        start=lambda *a, **k: unfinished, resume=lambda *a, **k: None, ui=ui,
    )

    ((question, options),) = asked
    assert question == "resume /implement #7 where it stopped: waiting for your review?"
    assert options == [
        ("y", "continue from there"),
        ("n", "abandon: drop this run's checkpoint; your files stay as they are"),
    ]
    assert "r1" not in console.export_text()


def test_first_run_asks_the_background_before_the_models(tmp_path, monkeypatch):
    import yaml

    monkeypatch.delenv("COLORFGBG", raising=False)
    home = tmp_path / "home"
    (tmp_path / "repo").mkdir()
    ui, console = terminal(["2", "ollama", "custom", *["1"] * 6])
    monkeypatch.setattr("k0ntrol.frontends.setup._default_lister", lambda *_: ["m"])

    ui.first_run(tmp_path / "repo", home)

    assert "Terminal background" in console.export_text()
    saved = yaml.safe_load((home / ".k0ntrol" / "config.yaml").read_text())
    assert saved["ui"] == {"theme": "light"}  # option 2 is light when dark is preselected
    assert saved["agents"]


def test_first_run_applies_the_chosen_background_at_once(tmp_path, monkeypatch):
    from k0ntrol.frontends import theme

    monkeypatch.delenv("COLORFGBG", raising=False)
    (tmp_path / "repo").mkdir()
    ui, _ = terminal(["2", "ollama", "custom", *["1"] * 6])
    monkeypatch.setattr("k0ntrol.frontends.setup._default_lister", lambda *_: ["m"])
    before = theme.ACTIVE
    try:
        theme.apply("dark")
        ui.first_run(tmp_path / "repo", tmp_path / "home")
        assert theme.ACTIVE == "light"
    finally:
        theme.apply(before)
