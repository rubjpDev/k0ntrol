import threading
from pathlib import Path

import pytest

from k0ntrol.frontends.session import run_session
from k0ntrol.memory.layout import MEM, RULES
from k0ntrol.memory.session import add_mem_proposal, list_pending_mem_proposals


def config(**overrides):
    cfg = {
        "threshold_lines": 350,
        "test_cmd": "pytest -q",
        "gates": [],
        "agents": {"codebase-info": {"provider": "anthropic", "model": "claude-haiku-5-5"}},
    }
    cfg.update(overrides)
    return cfg


def _seed_mem_files(root: Path) -> tuple[Path, Path, Path]:
    mem = root / ".k0-mem" / "General_mem" / "Mem.md"
    rules = root / ".k0-mem" / "General_mem" / "Rules.md"
    topology = root / ".k0-mem" / "Project_topology" / root.name / "strategy.md"
    mem.parent.mkdir(parents=True, exist_ok=True)
    topology.parent.mkdir(parents=True, exist_ok=True)
    mem.write_text(MEM, encoding="utf-8")
    rules.write_text(RULES, encoding="utf-8")
    topology.write_text("human owned\n", encoding="utf-8")
    return mem, rules, topology


def test_help_stays_on_screen_and_quit_exits(tmp_path):
    lines = iter(["/help", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
    )
    assert code == 0
    text = "\n".join(shown)
    assert "› /help" in text
    assert "/codebase-info" in text
    assert "/implement" in text
    assert "/story-refinement" in text
    assert "/quit" in text
    assert "/fast" not in text
    assert "/full" not in text
    assert "\x1b[?1049h" not in text


def test_blank_and_unknown_stay_in_session(tmp_path):
    lines = iter(["", "/nope", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
    )
    assert code == 0
    assert "unknown command: /nope" in "\n".join(shown)


@pytest.mark.parametrize("command", ["/fast", "/full"])
def test_retired_commands_print_a_hint_and_start_nothing(tmp_path, command):
    """`/fast` and `/full` are retired: each prints a one-line hint naming
    its replacement and never reaches the work seam."""
    calls = []

    lines = iter([f"{command} some work", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=lambda *a, **kw: calls.append(a),
    )
    assert code == 0
    assert calls == []
    hints = [line for line in shown if command in line and not line.startswith("›")]
    assert len(hints) == 1
    assert "/implement" in hints[0] and "/story-refinement" in hints[0]


def test_implement_routes_to_the_work_seam(tmp_path):
    """``/implement <task>`` drives the working-tree graph through the
    start→Pending→resume loop."""
    from k0ntrol.workflow import Outcome

    calls = []

    def fake_start(kind, task, **kwargs):
        calls.append(("start", kind, task))
        return Outcome(run="r1", outcome="done")

    lines = iter(["/implement add a calc module", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=fake_start,
    )
    assert code == 0
    assert calls == [("start", "implement", "add a calc module")]


def test_implement_drives_the_pending_gate_to_done(tmp_path):
    """The REPL renders Pending (question + answers + detail), reads the
    answer and calls resume until the run ends."""
    from k0ntrol.workflow import Outcome, Pending

    calls = []

    def fake_start(kind, task, **kwargs):
        calls.append(("start", kind, task))
        return Pending(
            run="r1",
            gate="diff",
            question="tests are green — keep the change?",
            answers=("y", "n"),
            detail=" M calc.py",
        )

    def fake_resume(run_id, decision, **kwargs):
        calls.append(("resume", run_id, decision))
        return Outcome(run=run_id, outcome="done")

    lines = iter(["/implement add a calc module", "y", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=fake_start,
        resume=fake_resume,
    )
    assert code == 0
    text = "\n".join(shown)
    assert calls == [("start", "implement", "add a calc module"), ("resume", "r1", "y")]
    assert "tests are green — keep the change?" in text
    assert "y/n" in text
    assert " M calc.py" in text
    assert "done" in text


def test_implement_refusal_is_shown(tmp_path):
    from k0ntrol.workflow import RunRefused

    def refusing(kind, task, **kwargs):
        raise RunRefused("a run is already open; use another git worktree")

    lines = iter(["/implement fix bug", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=refusing,
    )
    assert code == 0
    assert "another git worktree" in "\n".join(shown)


def test_implement_bad_gate_answer_reasks(tmp_path):
    from k0ntrol.workflow import Outcome, Pending, RunRefused

    pending = Pending(run="r1", gate="diff", question="keep?", answers=("y", "n"))
    decisions = []

    def fake_resume(run_id, decision, **kwargs):
        decisions.append(decision)
        if decision != "y":
            raise RunRefused(f"answer {decision!r} is not one of: y, n")
        return Outcome(run=run_id, outcome="done")

    lines = iter(["/implement task", "maybe", "y", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=lambda *a, **k: pending,
        resume=fake_resume,
    )
    assert code == 0
    assert decisions == ["maybe", "y"]
    assert "not one of: y, n" in "\n".join(shown)


def test_ask_runs_the_ask_path(tmp_path):
    asked = []

    def fake_ask(question, **kwargs):
        asked.append(question)
        kwargs["write"]("an answer")
        kwargs["on_text"]("an answer")

    lines = iter(["/codebase-info what is x?", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        ask=fake_ask,
    )
    assert code == 0
    assert asked == ["what is x?"]
    assert "an answer" in "\n".join(shown)


def test_one_sitting_id_reaches_ask_start_and_resume(tmp_path):
    """The session memory file's stem is the sitting id every call carries."""
    from k0ntrol.workflow import Outcome, Pending

    seen = []

    def fake_ask(question, **kwargs):
        seen.append(("ask", kwargs.get("session")))

    def fake_start(kind, task, **kwargs):
        seen.append(("start", kwargs.get("session")))
        return Pending(run="r1", gate="diff", question="keep?", answers=("y", "n"))

    def fake_resume(run_id, decision, **kwargs):
        seen.append(("resume", kwargs.get("session")))
        return Outcome(run=run_id, outcome="done")

    lines = iter(["/codebase-info what is x?", "plain chat", "/implement fix it", "y", "/quit"])
    run_session(
        lambda: next(lines),
        lambda text: None,
        root=tmp_path,
        config=config(),
        ask=fake_ask,
        start=fake_start,
        resume=fake_resume,
    )

    (transcript,) = (tmp_path / ".k0-mem" / "sessions").glob("*.txt")
    assert seen == [
        ("ask", transcript.stem),
        ("ask", transcript.stem),
        ("start", transcript.stem),
        ("resume", transcript.stem),
    ]


def test_work_commands_do_not_touch_the_disk_beyond_the_transcript(tmp_path):
    from k0ntrol.workflow import Outcome

    lines = iter(["/implement add checkout", "/story-refinement fix bug", "/codebase-info what is x?", "/quit"])
    code = run_session(
        lambda: next(lines),
        lambda _line: None,
        root=tmp_path,
        config=config(),
        ask=lambda question, **kwargs: None,
        start=lambda *a, **k: Outcome(run="r1", outcome="done"),
    )
    assert code == 0
    assert not (tmp_path / "spec.md").exists()
    assert list(tmp_path.iterdir()) == [tmp_path / ".k0-mem"]


def test_ctrl_c_and_eof_exit_zero(tmp_path):
    def interrupt():
        raise KeyboardInterrupt

    assert (
        run_session(interrupt, lambda _line: None, root=tmp_path, config=config()) == 0
    )

    def end():
        raise EOFError

    assert run_session(end, lambda _line: None, root=tmp_path, config=config()) == 0


def test_transcript_rereads_what_was_shown(tmp_path):
    lines = iter(["/help", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
    )
    assert code == 0
    files = list((tmp_path / ".k0-mem" / "sessions").glob("*.txt"))
    assert len(files) == 1
    text = files[0].read_text(encoding="utf-8")
    for chunk in shown:
        assert chunk in text


def test_session_prints_the_banner_once(tmp_path):
    from k0ntrol import __version__

    lines = iter(["/quit"])
    shown = []
    run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        color=False,
    )
    text = "\n".join(shown)
    assert text.count("▄█████▙") == 1
    assert f"k0ntrol v{__version__}" in text
    assert str(tmp_path) in text
    assert "\x1b" not in text


def test_banner_shows_the_configured_provider(tmp_path):
    lines = iter(["/quit"])
    shown = []
    run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(agents={"codebase-info": {"provider": "ollama", "model": "m"}}),
        color=False,
    )
    assert "ollama" in "\n".join(shown)


def test_terminal_echo_is_not_reprinted_but_is_recorded(tmp_path):
    lines = iter(["/help", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        echo_input=False,
    )
    assert code == 0
    output = "\n".join(shown)
    assert "› /help" not in output
    transcript = next((tmp_path / ".k0-mem" / "sessions").glob("*.txt"))
    assert "› /help" in transcript.read_text(encoding="utf-8")


def test_session_y_at_prompt_appends_mem_proposal(tmp_path):
    mem, rules, topology = _seed_mem_files(tmp_path)
    add_mem_proposal(tmp_path, "Prefer sqlite for checkout state")
    lines = iter(["y", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
    )
    assert code == 0
    assert "Mem.md += Prefer sqlite for checkout state? y/n" in shown
    assert mem.read_text(encoding="utf-8") == MEM + "- Prefer sqlite for checkout state\n"
    assert rules.read_text(encoding="utf-8") == RULES
    assert topology.read_text(encoding="utf-8") == "human owned\n"
    assert list_pending_mem_proposals(tmp_path) == []


def test_session_n_at_prompt_drops_mem_proposal(tmp_path):
    mem, rules, topology = _seed_mem_files(tmp_path)
    add_mem_proposal(tmp_path, "Prefer sqlite for checkout state")
    lines = iter(["n", "/quit"])
    shown = []
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
    )
    assert code == 0
    assert "Mem.md += Prefer sqlite for checkout state? y/n" in shown
    assert mem.read_text(encoding="utf-8") == MEM
    assert rules.read_text(encoding="utf-8") == RULES
    assert topology.read_text(encoding="utf-8") == "human owned\n"
    assert list_pending_mem_proposals(tmp_path) == []


# --- reflect after each run ---------------------------------------------------


class _RecordingReflector:
    def __init__(self, shown: list[str] | None = None):
        self.calls: list = []
        self._shown = shown

    def ask_turn(self) -> None:
        self.calls.append("ask")

    def after_run(self, run: str, **_kwargs) -> None:
        snapshot = None if self._shown is None else list(self._shown)
        self.calls.append(("run", run, snapshot))

    def finish(self) -> None:
        self.calls.append("finish")


def test_an_ended_run_is_reflected_after_the_outcome(tmp_path):
    from k0ntrol.workflow import Outcome

    shown = []
    reflector = _RecordingReflector(shown)
    lines = iter(["/implement fix bug", "/quit"])
    code = run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=lambda *a, **k: Outcome(run="r1", outcome="done"),
        reflector=reflector,
    )
    assert code == 0
    (call, *rest) = reflector.calls
    kind, run, snapshot = call
    assert kind == "run"
    assert run == "r1"
    assert "run done" in snapshot  # the outcome was already shown
    assert rest == ["finish"]  # /quit waited


def test_every_outcome_kind_is_reflected(tmp_path):
    from k0ntrol.workflow import Outcome

    reflector = _RecordingReflector()
    starts = iter(
        [
            Outcome(run="r1", outcome="done"),
            Outcome(run="r2", outcome="stuck", reason="no spec"),
            Outcome(run="r3", outcome="rejected", reason="gate n"),
        ]
    )
    lines = iter(["/implement a", "/implement b", "/implement c", "/quit"])
    code = run_session(
        lambda: next(lines),
        lambda _line: None,
        root=tmp_path,
        config=config(),
        start=lambda *a, **k: next(starts),
        reflector=reflector,
    )
    assert code == 0
    assert [call[1] for call in reflector.calls[:-1]] == ["r1", "r2", "r3"]
    assert reflector.calls[-1] == "finish"


def test_a_paused_run_is_not_reflected(tmp_path):
    from k0ntrol.workflow import Pending

    reflector = _RecordingReflector()
    inputs = iter(["/implement fix", KeyboardInterrupt(), "/quit"])

    def read_line():
        item = next(inputs)
        if isinstance(item, BaseException):
            raise item
        return item

    pending = Pending(run="r1", gate="diff", question="keep?", answers=("y", "n"))
    code = run_session(
        read_line,
        lambda _line: None,
        root=tmp_path,
        config=config(),
        start=lambda *a, **k: pending,
        reflector=reflector,
    )
    assert code == 0
    assert reflector.calls == ["finish"]


def test_a_refused_or_failed_start_is_not_reflected(tmp_path):
    reflector = _RecordingReflector()

    def boom(*a, **k):
        raise RuntimeError("kaput")

    lines = iter(["/implement fix", "/quit"])
    code = run_session(
        lambda: next(lines),
        lambda _line: None,
        root=tmp_path,
        config=config(),
        start=boom,
        reflector=reflector,
    )
    assert code == 0
    assert reflector.calls == ["finish"]


def test_quit_reflects_pending_ask_turns_once(tmp_path):
    reflector = _RecordingReflector()

    def fake_ask(question, **kwargs):
        kwargs["on_text"]("an answer")
        return object()  # a completed CODEBASE-INFO turn

    lines = iter(["/codebase-info one", "/codebase-info two", "/quit"])
    code = run_session(
        lambda: next(lines),
        lambda _line: None,
        root=tmp_path,
        config=config(),
        ask=fake_ask,
        reflector=reflector,
    )
    assert code == 0
    assert reflector.calls == ["ask", "ask", "finish"]


def test_a_refused_ask_is_not_a_pending_turn(tmp_path):
    reflector = _RecordingReflector()

    def refusing_ask(question, **kwargs):
        kwargs["write"]("doctor said no")
        return None

    lines = iter(["/codebase-info one", "/quit"])
    code = run_session(
        lambda: next(lines),
        lambda _line: None,
        root=tmp_path,
        config=config(),
        ask=refusing_ask,
        reflector=reflector,
    )
    assert code == 0
    assert reflector.calls == ["finish"]


def test_quit_waits_for_a_running_reflect(tmp_path):
    from k0ntrol.workflow import Outcome

    entered = threading.Event()
    release = threading.Event()
    inside_finish = threading.Event()

    class SlowReflector(_RecordingReflector):
        def after_run(self, run, **kwargs):
            super().after_run(run, **kwargs)
            entered.set()

        def finish(self):
            inside_finish.set()
            release.wait(5)
            super().finish()

    reflector = SlowReflector()
    lines = iter(["/implement fix", "/quit"])
    done = []

    def session():
        done.append(
            run_session(
                lambda: next(lines),
                lambda _line: None,
                root=tmp_path,
                config=config(),
                start=lambda *a, **k: Outcome(run="r1", outcome="done"),
                reflector=reflector,
            )
        )

    thread = threading.Thread(target=session)
    thread.start()
    assert entered.wait(5)
    assert inside_finish.wait(5)
    assert done == []  # /quit is blocked on the running reflect
    release.set()
    thread.join(5)
    assert done == [0]


def _unfinished_session(tmp_path, answer):
    from k0ntrol.workflow import Outcome, Unfinished

    calls = []
    results = iter([Unfinished(run="r1", node="review_gate"),
                    Outcome(run="r2", outcome="done")])

    def fake_start(kind, task, **kwargs):
        calls.append(("start", kind, task))
        return next(results)

    def fake_resume(run_id, decision, **kwargs):
        calls.append(("resume", run_id, decision))
        return Outcome(run=run_id, outcome="done")

    def fake_abandon(run_id, **kwargs):
        calls.append(("abandon", run_id))

    lines = iter(["/implement #7", answer, "/quit"])
    shown = []
    run_session(
        lambda: next(lines), shown.append, root=tmp_path, config=config(),
        start=fake_start, resume=fake_resume, abandon=fake_abandon,
    )
    return calls, "\n".join(shown)


def test_implement_y_at_the_unfinished_prompt_resumes_the_run(tmp_path):
    calls, text = _unfinished_session(tmp_path, "y")

    assert "resume /implement #7 where it stopped: waiting for your review? [y/n]" in text
    assert "  y  continue from there" in text
    assert "  n  abandon: drop this run's checkpoint; your files stay as they are" in text
    assert "r1" not in text
    assert calls == [("start", "implement", "#7"), ("resume", "r1", None)]


def test_implement_n_at_the_unfinished_prompt_abandons_and_starts_fresh(tmp_path):
    calls, text = _unfinished_session(tmp_path, "n")

    assert calls == [
        ("start", "implement", "#7"), ("abandon", "r1"), ("start", "implement", "#7"),
    ]
    assert "run done" in text


def test_implement_n_with_a_dirty_tree_keeps_the_run_and_says_how_to_go_on(tmp_path):
    from k0ntrol.workflow import RunRefused, Unfinished

    calls = []

    def fake_start(kind, task, **kwargs):
        calls.append("start")
        return Unfinished(run="r1", node="test_gate")

    def refusing_abandon(run_id, **kwargs):
        calls.append("abandon")
        raise RunRefused(
            ["refusing to run /implement on a dirty working tree:", "?? tests/t.py"]
        )

    lines = iter(["/implement #7", "n", "/quit"])
    shown = []
    run_session(
        lambda: next(lines), shown.append, root=tmp_path, config=config(),
        start=fake_start, resume=lambda *a, **k: None, abandon=refusing_abandon,
    )

    text = "\n".join(shown)
    assert calls == ["start", "abandon"]  # no fresh start after the refusal
    assert "dirty working tree" in text and "?? tests/t.py" in text
    assert "run r1 is kept" in text and "answer y to resume it" in text


def test_plain_gate_prints_the_diff_after_the_detail(tmp_path):
    from k0ntrol.workflow import Outcome, Pending

    pending = Pending(run="r1", gate="review", question="approve?", answers=("ok",),
                      detail="the review", diff="diff --git a/x b/x\n+y\n")
    lines = iter(["/implement task", "ok", "/quit"])
    shown = []
    run_session(
        lambda: next(lines),
        shown.append,
        root=tmp_path,
        config=config(),
        start=lambda *a, **k: pending,
        resume=lambda run_id, decision, **kw: Outcome(run=run_id, outcome="done"),
    )
    text = "\n".join(shown)
    assert text.index("the review") < text.index("diff --git a/x b/x") < text.index("approve?")


@pytest.mark.parametrize(
    ("line", "kind", "task"),
    [
        ("/story-refinement add a checkout page", "plan", "add a checkout page"),
        ("/story-refinement #4", "plan", "#4"),
        ("/product-research which queue library?", "research", "which queue library?"),
        ("/product-research #9", "research", "#9"),
        ("/research which queue library?", "research", "which queue library?"),  # aliases (#244)
        ("/plan #4", "plan", "#4"),
        ("/triage #5", "triage", "#5"),
        ("/implement #12", "implement", "#12"),
        ("#12", "implement", "#12"),  # a bare issue ref routes to /implement
    ],
)
def test_each_new_command_starts_its_graph_with_the_text_or_ref(tmp_path, line, kind, task):
    from k0ntrol.workflow import Outcome

    calls = []

    def fake_start(kind, task, **kwargs):
        calls.append((kind, task))
        return Outcome(run="r1", outcome="done")

    lines = iter([line, "/quit"])
    run_session(lambda: next(lines), lambda _: None, root=tmp_path, config=config(),
                start=fake_start)
    assert calls == [(kind, task)]


def test_help_lists_the_new_commands(tmp_path):
    lines = iter(["/help", "/quit"])
    shown = []
    run_session(lambda: next(lines), shown.append, root=tmp_path, config=config())
    text = "\n".join(shown)
    for command in ("/codebase-info", "/story-refinement", "/product-research", "/implement", "/triage"):
        assert command in text
    for alias in ("/ask", "/research", "/plan"):
        assert alias not in text


def test_a_free_text_gate_takes_the_whole_line_without_listing_answers(tmp_path):
    from k0ntrol.workflow import Outcome, Pending

    decisions = []

    def fake_start(kind, task, **kwargs):
        return Pending(run="r1", gate="round", question="answer the round's questions in one line",
                       answers=(), detail="1. Postgres? (recommended: yes)")

    def fake_resume(run_id, decision, **kwargs):
        decisions.append(decision)
        return Outcome(run=run_id, outcome="done")

    lines = iter(["/story-refinement add billing", "1 no: use SQLite", "/quit"])
    shown = []
    run_session(lambda: next(lines), shown.append, root=tmp_path, config=config(),
                start=fake_start, resume=fake_resume)
    assert decisions == ["1 no: use SQLite"]
    assert "answer the round's questions in one line" in shown


def test_outcome_text_prints_the_branch_and_pr_url():
    from k0ntrol.frontends.session import _outcome_text
    from k0ntrol.workflow import Outcome

    text = _outcome_text(
        Outcome(run="r", outcome="done", ms=1000, branch="k0/3-x",
                change_url="https://github.com/o/r/pull/3")
    )
    assert text == "done in 1s · k0/3-x · https://github.com/o/r/pull/3"


def test_outcome_text_lists_each_published_issue():
    from k0ntrol.frontends.session import _outcome_text
    from k0ntrol.workflow import Outcome

    text = _outcome_text(
        Outcome(run="r", outcome="done", ms=1000,
                published=(("1", "https://x/issues/1"), ("2", "https://x/issues/2")))
    )
    assert text.splitlines() == [
        "done in 1s", "  #1 https://x/issues/1", "  #2 https://x/issues/2"
    ]

def test_plain_gate_shows_the_pause_hint_and_the_github_effect(tmp_path):
    from k0ntrol.workflow import Outcome, Pending

    pending = Pending(run="r1", gate="outcome", question="apply?", answers=("ok",),
                      effect="Apply: labels and comments on #42")
    lines = iter(["/triage #42", "ok", "/quit"])
    shown = []
    run_session(
        lambda: next(lines), shown.append, root=tmp_path, config=config(),
        start=lambda *a, **k: pending,
        resume=lambda run_id, decision, **kw: Outcome(run=run_id, outcome="done"),
    )
    text = "\n".join(shown)
    assert "Ctrl-C pauses · resume later, or abandon at the resume prompt" in text
    assert text.index("Apply: labels and comments on #42") < text.index("apply?")


class _PickerUI:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.asked = []

    def confirm(self, question, options=None):
        self.asked.append((question, options))
        return next(self.answers)


def _seed_three(tmp_path):
    for body in ("alpha", "beta", "gamma"):
        add_mem_proposal(tmp_path, body)


def test_mem_group_picker_approves_all_with_one_prompt(tmp_path):
    from k0ntrol.frontends.session import _offer_mem_with_ui

    _seed_three(tmp_path)
    ui = _PickerUI(["all"])
    _offer_mem_with_ui(ui, tmp_path)
    assert len(ui.asked) == 1
    for body in ("alpha", "beta", "gamma"):
        assert body in ui.asked[0][0]
    assert list_pending_mem_proposals(tmp_path) == []
    mem = (tmp_path / ".k0-mem" / "General_mem" / "Mem.md").read_text(encoding="utf-8")
    assert all(f"- {b}\n" in mem for b in ("alpha", "beta", "gamma"))


def test_mem_group_picker_rejects_all(tmp_path):
    from k0ntrol.frontends.session import _offer_mem_with_ui

    _seed_three(tmp_path)
    ui = _PickerUI(["none"])
    _offer_mem_with_ui(ui, tmp_path)
    assert list_pending_mem_proposals(tmp_path) == []
    assert not (tmp_path / ".k0-mem" / "General_mem" / "Mem.md").exists()


def test_mem_group_picker_pick_some_asks_each(tmp_path):
    from k0ntrol.frontends.session import _offer_mem_with_ui

    _seed_three(tmp_path)
    ui = _PickerUI(["some", "y", "n", "y"])
    _offer_mem_with_ui(ui, tmp_path)
    mem = (tmp_path / ".k0-mem" / "General_mem" / "Mem.md").read_text(encoding="utf-8")
    assert "- alpha\n" in mem and "- gamma\n" in mem and "beta" not in mem
    assert list_pending_mem_proposals(tmp_path) == []


def test_mem_single_proposal_keeps_yes_no_picker(tmp_path):
    from k0ntrol.frontends.session import _offer_mem_with_ui

    add_mem_proposal(tmp_path, "solo")
    ui = _PickerUI(["y"])
    _offer_mem_with_ui(ui, tmp_path)
    assert ui.asked[0][1] is None
    assert list_pending_mem_proposals(tmp_path) == []


def test_every_graph_node_has_a_plain_resume_phrase(tmp_path):
    from k0ntrol.frontends.session import STEP_PHRASES
    from k0ntrol.workflow.run import _BUILDERS
    from k0ntrol.workflow.context import RunContext

    nodes = set()
    for kind, build in _BUILDERS.items():
        ctx = RunContext(root=tmp_path, cfg={"agents": {}}, kind=kind)
        nodes |= set(build(ctx, None).get_graph().nodes) - {"__start__", "__end__"}

    assert nodes - set(STEP_PHRASES) == set()
    assert all("_" not in phrase for phrase in STEP_PHRASES.values())


def test_ask_is_an_alias_of_codebase_info(tmp_path):
    asked = []
    lines = iter(["/ask what is x?", "/codebase-info and y?", "/quit"])
    run_session(lambda: next(lines), lambda _: None, root=tmp_path, config=config(),
                ask=lambda question, **kwargs: asked.append(question))
    assert asked == ["what is x?", "and y?"]


@pytest.mark.parametrize(
    ("line", "command"),
    [("/plan add billing", "/story-refinement"), ("/research which db?", "/product-research")],
)
def test_the_resume_question_names_the_command_not_the_kind(tmp_path, line, command):
    from k0ntrol.workflow import Outcome, Unfinished

    resumed = []

    def fake_resume(run_id, decision, **kwargs):
        resumed.append(run_id)
        return Outcome(run=run_id, outcome="done")

    lines = iter([line, "y", "/quit"])
    shown = []
    run_session(lambda: next(lines), shown.append, root=tmp_path, config=config(),
                start=lambda *a, **k: Unfinished(run="r1", node="round_gate"),
                resume=fake_resume)
    text = line.split(" ", 1)[1]
    assert any(f"resume {command} {text} where it stopped" in entry for entry in shown)
    assert resumed == ["r1"]
