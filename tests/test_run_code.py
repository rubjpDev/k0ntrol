"""PoC K0-2: codebase-info calls its read tools from JavaScript.

``K0_RUN_CODE`` turns it on: ``both`` adds ``run_code`` next to the direct
tools, ``only`` leaves ``run_code`` alone. Unset, nothing changes.
"""

import json
import subprocess
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from fakes import FakeChatModel, cfg_with
from k0ntrol import agents
from k0ntrol.agents import ALLOWLISTS, agent_tools, build_agent
from k0ntrol.events import EventWriter, K0EventHandler
from k0ntrol.frontends.ask import answer_ask
from k0ntrol.providers import Check

READ_BOTH = """
const [a, b] = await Promise.all([
  tools.readFile({ path: "a.txt" }),
  tools.readFile({ path: "b.txt" }),
]);
a + "+" + b
"""


@pytest.fixture
def repo(tmp_path):
    (tmp_path / ".k0-mem").mkdir()
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=hunter2\n", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def _code(*programs, answer="done"):
    """A model that sends ``programs`` in one turn, then answers."""
    calls = [
        {"name": "run_code", "args": {"code": code}, "id": f"c{index}"}
        for index, code in enumerate(programs)
    ]
    return FakeChatModel(
        messages=[AIMessage(content="", tool_calls=calls), AIMessage(content=answer)]
    )


def _cfg(model_calls=5):
    entry = {"provider": "anthropic", "model": "m", "model_calls": model_calls}
    return cfg_with(
        {"codebase-info": entry},
        helpers={"bulk_read": {"provider": "anthropic", "model": "m"}},
    )


def _init(model):
    return lambda _model, *, model_provider=None, **kwargs: model


def _agent(root, model, *, replace=None, model_calls=5):
    cfg = _cfg(model_calls)
    tools = agent_tools("codebase-info", root=root, cfg=cfg, init=_init(model))
    tools = [replace if replace and t.name == replace.name else t for t in tools]
    return build_agent("codebase-info", cfg, tools, root=root, init=_init(model))


def _results(result):
    return [m.content for m in result.messages if isinstance(m, ToolMessage)]


def _bound(model):
    return {t.name for t in model.bound_tools}


def _system_prompt(model):
    return model.invocations[0][0].text


# --- the switch ---------------------------------------------------------------


def test_off_by_default_the_tools_and_prompt_are_unchanged(repo, monkeypatch):
    monkeypatch.delenv("K0_RUN_CODE", raising=False)
    model = FakeChatModel(messages=["done"])

    _agent(repo, model).invoke([HumanMessage("q")])

    assert _bound(model) == set(ALLOWLISTS["codebase-info"])
    assert _system_prompt(model) == agents._system_prompt("codebase-info", repo)


@pytest.mark.parametrize(
    ("mode", "bound"),
    [("both", {*ALLOWLISTS["codebase-info"], "run_code"}), ("only", {"run_code"})],
)
def test_the_switch_picks_the_tools_the_model_gets(repo, monkeypatch, mode, bound):
    monkeypatch.setenv("K0_RUN_CODE", mode)
    model = FakeChatModel(messages=["done"])

    _agent(repo, model).invoke([HumanMessage("q")])

    assert _bound(model) == bound
    for name in ("readFile", "listFiles", "grep", "bulkRead", "searchMemory"):
        assert f"tools.{name}(" in _system_prompt(model)


def test_an_unknown_mode_is_refused(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "yes")
    with pytest.raises(ValueError, match="K0_RUN_CODE"):
        _agent(repo, FakeChatModel(messages=[]))


def test_other_agents_never_get_run_code(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "both")
    model = FakeChatModel(messages=["done"])
    entry = {"provider": "anthropic", "model": "m", "model_calls": 5}
    cfg = {**cfg_with({"implementer": entry}), "test_cmd": "true"}
    names = agents.allowlist_for("implementer", tracker=False)
    tools = agent_tools("implementer", root=repo, cfg=cfg, init=_init(model))

    build_agent(
        "implementer", cfg, tools, root=repo, init=_init(model), allowlist=names
    ).invoke([HumanMessage("q")])

    assert _bound(model) == set(names)


# --- programs -----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["both", "only"])
@pytest.mark.parametrize("run", ["invoke", "stream"])
def test_a_program_reads_two_files_through_the_sync_runtime(repo, monkeypatch, mode, run):
    monkeypatch.setenv("K0_RUN_CODE", mode)

    result = getattr(_agent(repo, _code(READ_BOTH)), run)([HumanMessage("q")])

    assert "alpha+beta" in _results(result)[0]
    assert result.text == "done"


def test_promise_all_runs_the_tool_calls_at_the_same_time(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "both")
    spans = []

    @tool
    def read_file(path: str) -> str:
        """Read one file."""
        start = time.monotonic()
        time.sleep(0.2)
        spans.append((start, time.monotonic()))
        return path

    _agent(repo, _code(READ_BOTH), replace=read_file).invoke([HumanMessage("q")])

    (_, first_end), (second_start, _) = sorted(spans)
    assert second_start < first_end


def test_each_inner_call_writes_its_own_tool_event(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "both")
    log = repo / "events.jsonl"
    handler = K0EventHandler(EventWriter(log, chat="chat-1", mask=[]))
    program = READ_BOTH + "; await tools.readFile({ path: '.env' })"

    _agent(repo, _code(program)).invoke(
        [HumanMessage("q")], config={"callbacks": [handler]}
    )

    events = [json.loads(line) for line in log.read_text().splitlines()]
    reads = [e for e in events if e.get("tool") == "read_file"]
    assert {(e["agent"], e["path"], e["ok"]) for e in reads} == {
        ("codebase-info", "a.txt", True),
        ("codebase-info", "b.txt", True),
        ("codebase-info", ".env", False),
    }
    assert [e["denied"] for e in reads if not e["ok"]] == ["path_guard"]


def test_a_refused_read_reaches_the_model_and_the_run_goes_on(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "both")

    result = _agent(repo, _code("await tools.readFile({ path: '.env' })")).invoke(
        [HumanMessage("q")]
    )

    assert "not a readable file: .env" in _results(result)[0]
    assert "hunter2" not in str(result.messages)
    assert result.text == "done"


def test_a_program_that_catches_a_refusal_does_not_learn_why(repo, monkeypatch):
    """A PoC finding, not a wish: quickjs-rs hides the host error's text."""
    monkeypatch.setenv("K0_RUN_CODE", "both")
    program = """
    let seen;
    try { await tools.readFile({ path: ".env" }) } catch (e) { seen = e.message }
    seen
    """

    result = _agent(repo, _code(program)).invoke([HumanMessage("q")])

    assert "Host function failed" in _results(result)[0]
    assert "not a readable file" not in _results(result)[0]


def test_an_endless_loop_stops_and_the_run_goes_on(repo, monkeypatch):
    """Warmed up first: the package builds its interpreter under the same
    limit, and a slow cold start there ends the run (a PoC finding)."""
    monkeypatch.setenv("K0_RUN_CODE", "both")
    _agent(repo, _code("1")).invoke([HumanMessage("q")])
    monkeypatch.setattr(agents, "_RUN_CODE_TIMEOUT", 0.5)

    result = _agent(repo, _code("while (true) {}")).invoke([HumanMessage("q")])

    assert "Timeout" in _results(result)[0]
    assert result.text == "done"


def test_two_programs_in_one_turn_both_give_a_readable_result(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "both")

    @tool
    def read_file(path: str) -> str:
        """Read one file."""
        time.sleep(0.2)
        return path

    result = _agent(repo, _code(READ_BOTH, READ_BOTH), replace=read_file).invoke(
        [HumanMessage("q")]
    )

    assert sum("a.txt+b.txt" in text for text in _results(result)) == 1
    assert sum("ConcurrentEval" in text for text in _results(result)) == 1
    assert result.text == "done"


def test_the_model_call_limit_still_ends_a_run_of_programs(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "both")
    turns = [
        AIMessage(
            content="",
            tool_calls=[{"name": "run_code", "args": {"code": "1"}, "id": f"c{i}"}],
        )
        for i in range(15)
    ]

    result = _agent(repo, FakeChatModel(messages=turns), model_calls=15).invoke(
        [HumanMessage("loop")]
    )

    assert result.limit_hit


# --- entry point --------------------------------------------------------------


def test_codebase_info_answers_through_run_code(repo, monkeypatch):
    monkeypatch.setenv("K0_RUN_CODE", "only")
    deltas = []

    result = answer_ask(
        "what is in both files?",
        root=repo,
        config=_cfg(),
        write=lambda line: None,
        on_text=deltas.append,
        init=_init(_code(READ_BOTH, answer="alpha and beta")),
        check=lambda cfg, **_kw: [Check("config", "ok", "valid")],
        refresh=lambda root, **_kw: "scanned",
    )

    assert "".join(deltas) == "alpha and beta"
    assert "alpha+beta" in _results(result)[0]
