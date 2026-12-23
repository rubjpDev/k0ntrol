"""K0-2: ask codebase-info the same questions in three setups and compare.

    uv run python docs/research/K0-2-code-mode/run.py --target <clone> --dry-run
    uv run python docs/research/K0-2-code-mode/run.py --target <clone> [--reps 1]
    uv run python docs/research/K0-2-code-mode/run.py --report

``--target`` is a separate clone at the commit the answers were checked on:
the agent reads any tracked file, so asked about this checkout it would find
the answer key. Without ``--dry-run`` every run calls the paid model. Results
append to ``results.jsonl``; finished runs are skipped, so it can be resumed.
``--max-usd`` covers every call ever logged in ``spend.txt``, not one session.
"""

import argparse
import json
import os
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage

from k0ntrol.agents import agent_tools, build_agent
from k0ntrol.config import load_config
from k0ntrol.credentials import load_credentials
from k0ntrol.events import EventWriter, K0EventHandler
from k0ntrol.memory.index import rebuild_index

HERE = Path(__file__).parent
QUESTIONS = json.loads((HERE / "questions.json").read_text())
SETUPS = {"A": "", "B": "both", "C": "only"}
COMMIT = "8b0081a"
MODEL, EFFORT = "gpt-6.2-sol", "low"  # codebase-info and bulk_read alike
# USD per token, OpenAI's price list on 2026-12-23. All uncached input is
# counted as a cache write, the dearer of the two.
PRICE_IN, PRICE_CACHED, PRICE_OUT = 2.5e-6, 0.1e-6, 10e-6
RESERVE_OUT = 6000  # output tokens set aside before a call; low effort uses far fewer
RESERVE_FIXED = 4000  # input tokens for tool schemas, which the messages don't show
ROUNDS_AT_ONCE = 3
_build_lock = threading.Lock()  # K0_RUN_CODE is read while the agent is built


class Ledger:
    """What all runs have spent, plus what the calls in flight may still cost."""

    def __init__(self, limit: float, log: Path | None) -> None:
        self.limit, self.log, self.lock = limit, log, threading.Lock()
        logged = log.read_text().split() if log and log.exists() else []
        self.spent, self.held = sum(map(float, logged)), 0.0

    def hold(self, usd: float) -> bool:
        with self.lock:
            fits = self.spent + self.held + usd <= self.limit
            self.held += usd if fits else 0
            return fits

    def settle(self, held: float, usd: float) -> None:
        with self.lock:
            self.held -= held
            self.spent += usd
            if self.log:
                with self.log.open("a") as fh:
                    fh.write(f"{usd:.8f}\n")


class Meter(BaseCallbackHandler):
    """One run's cost. Refuses a model call that could cross the limit."""

    raise_error = True

    def __init__(self, ledger: Ledger) -> None:
        self.ledger, self.calls, self.lock = ledger, {}, threading.Lock()
        self.usd, self.cached, self.stopped = 0.0, 0, False

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        chars = sum(len(str(m.content)) + len(str(getattr(m, "tool_calls", ""))) for m in messages[0])
        usd = (chars / 3 + RESERVE_FIXED) * PRICE_IN + RESERVE_OUT * PRICE_OUT
        if not self.ledger.hold(usd):
            self.stopped = True
            raise RuntimeError("spending limit reached")
        self.calls[run_id] = usd

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        usage = response.generations[0][0].message.usage_metadata
        cached = (usage.get("input_token_details") or {}).get("cache_read") or 0
        usd = ((usage["input_tokens"] - cached) * PRICE_IN + cached * PRICE_CACHED
               + usage["output_tokens"] * PRICE_OUT)
        self._settle(run_id, usd, cached)

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        if run_id in self.calls:  # cost unknown: count all that was set aside
            self._settle(run_id, self.calls[run_id], 0)

    def _settle(self, run_id, usd: float, cached: int) -> None:
        self.ledger.settle(self.calls.pop(run_id), usd)
        with self.lock:
            self.usd += usd
            self.cached += cached


def grade(question: dict, answer: str) -> list[str]:
    """The names of the expected facts ``answer`` misses."""
    return [n for n, p in question["facts"].items() if not re.search(p, answer, re.I)]


def fake_init(question: dict, setup: str):
    """A scripted model for the dry run: one lookup, then the answer key."""
    sys.path.insert(0, str(HERE.parents[2] / "tests"))
    from fakes import FakeChatModel

    call = {"name": "read_file", "args": {"path": "README.md"}, "id": "t"}
    if setup != "A":
        code = "(await tools.readFile({ path: 'README.md' })).length"
        call = {"name": "run_code", "args": {"code": code}, "id": "t"}
    usage = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}
    model = FakeChatModel(messages=[
        AIMessage(content="", tool_calls=[call], usage_metadata=usage),
        AIMessage(content=question["answer"], usage_metadata=usage),
    ])
    return lambda *_a, **_k: model


def run_one(question: dict, setup: str, rep: int, target: Path, cfg: dict,
            ledger: Ledger, dry: bool) -> dict | None:
    """The run's result row, or None when it must not count: the spending
    limit or the provider (key, quota, outage) cut it short."""
    init = fake_init(question, setup) if dry else init_chat_model
    log = Path(tempfile.mkdtemp()) / "events.jsonl"
    meter = Meter(ledger)
    callbacks = [K0EventHandler(EventWriter(log, chat="eval")), meter]
    row = {"id": f"{question['id']}-{setup}-{rep}", "question": question["id"],
           "kind": question["kind"], "setup": setup, "rep": rep, "model": MODEL, "effort": EFFORT}
    with _build_lock:
        os.environ["K0_RUN_CODE"] = SETUPS[setup]
        tools = agent_tools("codebase-info", root=target, cfg=cfg, init=init)
        agent = build_agent("codebase-info", cfg, tools, root=target, init=init)
    start = time.monotonic()
    try:
        result = agent.invoke([HumanMessage(question["question"])], config={"callbacks": callbacks})
        row |= {"answer": result.text, "limit_hit": result.limit_hit}
    except Exception as error:  # an agent that fails is a result, not a reason to stop
        if hasattr(error, "status_code") or "openai" in type(error).__module__:
            print(f"provider error: {type(error).__name__} {getattr(error, 'code', '')}")
            return None
        row |= {"answer": "", "error": f"{type(error).__name__}: {error}"[:500]}
    if meter.stopped:
        return None
    row["seconds"] = round(time.monotonic() - start, 2)
    row |= _usage(log) | {"cache_read": meter.cached, "usd": meter.usd}
    return row | {"missing": grade(question, row["answer"])}


def _usage(log: Path) -> dict:
    """Totals of the run's events, the bulk_read helper's calls included."""
    events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    models = [e for e in events if e["kind"] == "model"]
    tools = [e for e in events if e["kind"] == "tool"]
    return {
        "tokens_in": sum(e.get("tokens_in") or 0 for e in models),
        "tokens_out": sum(e.get("tokens_out") or 0 for e in models),
        "model_calls": len(models),
        "helper_calls": sum(bool(e.get("helper")) for e in models),
        "programs": sum(e["tool"] == "run_code" for e in tools),
        "tool_calls": sum(e["tool"] != "run_code" for e in tools),
        "tool_errors": [e.get("err") or "" for e in tools if not e["ok"]],
    }


def complete(rows: list[dict]) -> list[dict]:
    """Rows whose question and repeat ran in all three setups."""
    ran = {r["id"] for r in rows}
    return [r for r in rows if all(f"{r['question']}-{s}-{r['rep']}" in ran for s in SETUPS)]


def report(rows: list[dict]) -> None:
    rows = complete(rows)
    print(f"{'':16}" + "".join(f"{s:>12}" for s in SETUPS))
    multi = [r for r in rows if r["kind"] != "short"]
    for label, pool, key, how in [
        ("tokens in, 7 multi", multi, "tokens_in", statistics.median),
        ("tokens in, all", rows, "tokens_in", statistics.median),
        ("cached in, all", rows, "cache_read", statistics.median),
        ("tokens out, all", rows, "tokens_out", statistics.median),
        ("model calls", rows, "model_calls", statistics.median),
        ("tool calls", rows, "tool_calls", statistics.median),
        ("seconds", rows, "seconds", statistics.median),
        ("usd, total", rows, "usd", sum),
    ]:
        cells = [[r.get(key) or 0 for r in pool if r["setup"] == s] for s in SETUPS]
        print(f"{label:20}" + "".join(f"{how(c):12.4g}" if c else f"{'-':>12}" for c in cells))
    for label, bad in [("incomplete", lambda r: r["missing"]), ("failed", lambda r: r.get("error")),
                       ("hit call limit", lambda r: r.get("limit_hit"))]:
        counts = [f"{sum(bool(bad(r)) for r in rows if r['setup'] == s)}/"
                  f"{sum(r['setup'] == s for r in rows)}" for s in SETUPS]
        print(f"{label:20}" + "".join(f"{c:>12}" for c in counts))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1000, help="stop after this many")
    parser.add_argument("--max-usd", type=float, default=4.5)
    args = parser.parse_args()
    out = HERE / "results.jsonl"
    done = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    if args.report:
        report(done)
        return 0
    head = (args.target / ".git/HEAD").read_text().strip()
    if not head.startswith(COMMIT):
        sys.exit(f"--target must be a clone checked out at {COMMIT}, found {head}")
    cfg = load_config(args.target)
    for entry in (cfg["agents"]["codebase-info"], cfg["helpers"]["bulk_read"]):
        entry |= {"provider": "openai", "model": MODEL, "effort": EFFORT}
    if not args.dry_run:
        load_credentials(Path.home())
    rebuild_index(args.target)
    rows = [] if args.dry_run else done
    finished = {r["id"] for r in rows}
    ledger = Ledger(args.max_usd, None if args.dry_run else HERE / "spend.txt")
    # A round is one question in all three setups at once, so that a stop
    # leaves the setups comparable and each sees the same load.
    order = random.Random(2)
    rounds = [(q, n) for n in range(1, args.reps + 1) for q in order.sample(QUESTIONS, len(QUESTIONS))]
    todo = [[(q, s, n) for s in order.sample(list(SETUPS), 3) if f"{q['id']}-{s}-{n}" not in finished]
            for q, n in rounds]
    todo = [jobs for jobs in todo if jobs][: args.rounds]
    stop, save = threading.Event(), threading.Lock()

    def run_round(jobs: list) -> None:
        if stop.is_set():
            return
        with ThreadPoolExecutor(len(SETUPS)) as pool:
            new = list(pool.map(lambda job: run_one(*job, args.target, cfg, ledger, args.dry_run), jobs))
        kept = [row for row in new if row]
        with save:
            rows.extend(kept)
            if not args.dry_run:
                with out.open("a") as fh:
                    fh.writelines(json.dumps(row) + "\n" for row in kept)
        if len(kept) < len(jobs) and not stop.is_set():
            stop.set()
            print("stopped early: spending limit or provider error")

    with ThreadPoolExecutor(ROUNDS_AT_ONCE) as pool:
        list(pool.map(run_round, todo))
    report(rows)
    print(f"spent ${ledger.spent:.4f} of ${ledger.limit}")
    if args.dry_run:
        assert ledger.spent <= ledger.limit and abs(ledger.held) < 1e-9
        bad = [r for r in rows if r["missing"] or r.get("error") or r["tool_errors"]]
        assert not bad, bad
        assert all(r["usd"] > 0 for r in rows), "the spending limit needs a cost per run"
        assert all(len(grade(q, "")) == len(q["facts"]) for q in QUESTIONS)
        print("dry run ok: every answer key passes its own checks, an empty answer passes none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
