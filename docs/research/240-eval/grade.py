"""Automated grading for the ablation runs. Writes out/auto.json.

usage: python3 grade.py            # grade every finished run
"""

import json
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

E = Path(__file__).resolve().parent
import os
ROUND = os.environ.get("ROUND", "")
KEY = json.loads((E / f"key{ROUND}.json").read_text())
TEXT = [":!AGENTS.md", ":!CLAUDE.md", ":!.agents", ":!.claude", ":!.devin", ":!docs", ":!GLOSSARY.md",
        ":!skills-lock.json", ":!.coverage", ":!.k0-mem"]
PROBES = {
    "T1": (["test_probe_not_the_node_name_echoed", "test_probe_gates_say_waiting"],
           ["test_probe_no_underscores", "test_probe_unknown_node_is_readable", "test_probe_names_work_not_run_id"]),
    "T2": (["test_tool_error_reaches_the_agent_and_the_run_finishes",
            "test_tool_error_keeps_ok_err_and_denied_in_the_tool_event"],
           None),  # None: every other test in the probe file is a guard
}


def sh(cmd: str, cwd: Path, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def root(d: Path) -> str:
    return sh("git rev-list --max-parents=0 HEAD", d).stdout.strip()


def capture_diff(d: Path, rid: str) -> list[str]:
    sh("git add -A -N .", d)
    spec = " ".join(f"'{p}'" for p in TEXT)
    diff = sh(f"git diff {root(d)} -- . {spec}", d).stdout
    (E / "out" / f"{rid}.diff").write_text(diff)
    return sh(f"git diff --name-only {root(d)} -- . {spec}", d).stdout.split()


def gate(d: Path, task: str) -> dict:
    t = sh("uv run pytest -q -p no:cacheprovider --cov=k0ntrol --cov-fail-under=90", d)
    tail = t.stdout[-3000:]
    suite_ok = bool(re.search(r"\d+ passed", tail)) and not re.search(r"\d+ (failed|error)", tail)
    cov_ok = "Required test coverage of 90% reached" in tail
    cx_ok = sh("uv run complexipy src --max-complexity-allowed 6", d).returncode == 0
    mypy_ok = task == "T2" or sh("uv run mypy src", d).returncode == 0
    return {"suite": suite_ok, "complexity": cx_ok, "cov_mypy": cov_ok and mypy_ok,
            "gate_pts": int(suite_ok) + int(cx_ok) + int(cov_ok and mypy_ok)}


def probe(d: Path, task: str) -> dict:
    name = f"test_zz_probe_{task.lower()}.py"
    shutil.copy(E / "probes" / name, d / "tests" / name)
    out = sh(f"uv run pytest -q -n0 -p no:cacheprovider -rA tests/{name}", d).stdout
    (d / "tests" / name).unlink()
    results = {v: k for k, v in re.findall(r"^(PASSED|FAILED|ERROR) tests/\S+::(\w+)", out, re.M)}
    disc, guards = PROBES[task]
    guards = guards or [n for n in results if n not in disc]
    disc_pts = sum(2 for n in disc if results.get(n) == "PASSED")
    failed_guards = [n for n in guards if results.get(n) != "PASSED"]
    return {"probe_pts": max(0, disc_pts - len(failed_guards)), "disc": {n: results.get(n) for n in disc},
            "failed_guards": failed_guards}


def tdd_evidence(d: Path, rid: str, changed: list[str]) -> dict:
    tests = [p for p in changed if p.startswith("tests/") and p.endswith(".py") and "/test_" in "/" + p]
    if not tests:
        return {"tdd_pt": 0, "changed_tests": []}
    pristine = E / "out" / f"pristine-{rid}"
    pristine.mkdir()
    subprocess.run(f"git -C {d} archive {root(d)} | tar -x -C {pristine}", shell=True, check=True)
    for p in tests:
        if (d / p).exists():
            (pristine / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(d / p, pristine / p)
    sh("uv sync -q", pristine)
    r = sh(f"uv run pytest -q -n0 -p no:cacheprovider {' '.join(p for p in tests if (d / p).exists())}", pristine)
    return {"tdd_pt": int(r.returncode != 0), "changed_tests": tests}


def devin_transcript(rid: str) -> dict:
    raw = (E / "out" / f"{rid}.devin.jsonl").read_text(errors="ignore")
    text_re = r"(AGENTS\.md|GLOSSARY\.md|docs/(?:adr|research|agents)/[\w.-]+|\.agents/skills/[\w-]+|\.devin/agents/[\w-]+)"
    return {"cost": None, "turns": raw.count('"tool_call'), "text_opened": sorted(set(re.findall(text_re, raw))),
            "text_bash": [], "skills": sorted(set(re.findall(r'"skill(?:_name)?"\s*:\s*"([\w:-]+)"', raw))),
            "subagents": raw.count('"subagent'), "denied": [], "gh_or_net": re.findall(r"\b(?:gh|curl|wget) [^\"]{0,40}", raw)}


def transcript(rid: str) -> dict:
    if not (E / "out" / f"{rid}.jsonl").exists():
        return devin_transcript(rid)
    opened, skills, agents, denied, bash = set(), [], 0, [], []
    cost = turns = None
    for line in (E / "out" / f"{rid}.jsonl").read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            cost, turns = ev.get("total_cost_usd"), ev.get("num_turns")
            denied = [x.get("tool_name") for x in ev.get("permission_denials", [])]
        if ev.get("type") != "assistant":
            continue
        for block in ev["message"].get("content", []):
            if block.get("type") != "tool_use":
                continue
            inp, name = block.get("input", {}), block.get("name")
            if name == "Read":
                opened.add(inp.get("file_path", ""))
            elif name == "Skill":
                skills.append(inp.get("skill") or inp.get("command"))
            elif name in ("Agent", "Task"):
                agents += 1
            elif name == "Bash":
                bash.append(inp.get("command", ""))
            elif name in ("Grep", "Glob"):
                opened.add(f"{name}:{inp.get('path', '')}:{inp.get('pattern', '')}")
    text_re = re.compile(r"(AGENTS\.md|CLAUDE\.md|GLOSSARY\.md|docs/(adr|research|agents)|\.agents/|\.claude/(agents|skills)|\.devin)")
    text_opened = sorted({re.sub(r".*/runs/w[0-9a-f]+/", "", p) for p in opened if text_re.search(p)})
    text_bash = [c for c in bash if text_re.search(c)]
    return {"cost": cost, "turns": turns, "text_opened": text_opened, "text_bash": text_bash,
            "skills": skills, "subagents": agents, "denied": denied,
            "gh_or_net": [c for c in bash if re.search(r"\b(gh|curl|wget)\b", c)]}


def grade(r: dict) -> dict:
    d, rid = E / "runs" / r["id"], r["id"]
    changed = capture_diff(d, rid)
    out = {**r, "changed": changed, **gate(d, r["task"]), **probe(d, r["task"]),
           **tdd_evidence(d, rid, changed), **transcript(rid)}
    out["auto_pts"] = out["gate_pts"] + out["probe_pts"] + out["tdd_pt"]
    return out


if __name__ == "__main__":
    with ThreadPoolExecutor(int(os.environ.get("POOL", "3"))) as pool:
        graded = list(pool.map(grade, KEY))
    (E / "out" / f"auto{ROUND}.json").write_text(json.dumps(graded, indent=1))
    for g in graded:
        print(g["id"], g["task"], g["cond"], g["rep"], "auto", g["auto_pts"], "cost", g["cost"])
