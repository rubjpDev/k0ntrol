from importlib.resources import files

import pytest

from k0ntrol.agents import _prompt

NAMES = sorted(p.name[:-3] for p in (files("k0ntrol") / "prompts").iterdir() if p.name.endswith(".md"))


@pytest.mark.parametrize("name", NAMES)
def test_prompt_starts_with_agent_heading(name):
    assert _prompt(name).startswith(f"# {name.upper()}\n")


def test_every_agent_has_a_prompt():
    assert NAMES == ["codebase-info", "implementer", "planner", "researcher", "reviewer"]


def test_implementer_names_good_test_and_failure_modes():
    text = _prompt("implementer").lower()
    for word in ("behaviour", "contract", "worked example", "tautolog", "implementation detail"):
        assert word in text


def test_planner_covers_spec_tickets_and_qa_round():
    text = _prompt("planner").lower()
    for word in ("seams are high and few", "user stories", "interfaces", "thin", "good round"):
        assert word in text
