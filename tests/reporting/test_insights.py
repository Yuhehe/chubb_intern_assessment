import json
from types import SimpleNamespace

import pytest
from conftest import ROOT

from competesignal.analysis.factors import Factors, Ranking
from competesignal.analysis.metrics import Metric
from competesignal.config import load_settings
from competesignal.llm import LLMClient
from competesignal.reporting.insights import CHECK_PROMPT, SYSTEM_PROMPT, write_insights

FACTORS = Factors(
    lines=10,
    tested=["deductible"],
    acceptance=[],
    premium=[],
    acceptance_same_as=[],
    premium_same_as=[],
    ranking_price=Ranking(new=0.6, seen=0.6),
    ranking_found=Ranking(new=0.6, seen=0.6),
    ranking_all=Ranking(new=0.6, seen=0.6),
    fold_fields=[],
    false_alarms=0,
    metrics=[],
)
COMPARISON = SimpleNamespace(
    metrics=[Metric(id="our_lines", description="our coverage lines", value=10, text="10")],
    positions=[],
)
NOTHING = SimpleNamespace(metrics=[])
PROBLEM = {"finding": "T", "statement": "Price does not matter", "reason": "It does."}


@pytest.fixture
def ask(fake_claude, tmp_path):
    def run(*replies):
        for reply in replies:
            fake_claude.answer(json.dumps(reply))
        settings = load_settings(ROOT / "config.toml").llm
        llm = LLMClient(settings.write_model, settings, tmp_path / "cache", tmp_path / "log")
        return write_insights(llm, COMPARISON, NOTHING, NOTHING, FACTORS)

    return run


def draft(headline):
    finding = {"title": "T", "evidence": "{{our_lines}} lines", "action": "A", "limits": "L"}
    return {"headline": headline, "findings": [finding]}


def test_a_wrong_statement_is_written_again(ask, fake_claude):
    found = ask(draft("Wrong"), {"problems": [PROBLEM]}, draft("Right"), {"problems": []})
    conclusions, drafts, reviews = found
    assert conclusions.headline == "Right"
    assert [p.statement for p in conclusions.rejected] == ["Price does not matter"]
    assert conclusions.open_problems == []
    assert (len(drafts), len(reviews)) == (2, 2)
    # The check sees the figures filled in. The new draft sees what was wrong.
    assert "10 lines" in json.dumps(fake_claude.requests[1])
    assert "It does." in json.dumps(fake_claude.requests[2])
    assert "no clear link to acceptance: deductible" in json.dumps(fake_claude.requests[0])


def test_what_cannot_be_corrected_is_left_for_a_person(ask, fake_claude):
    wrong = (draft("Wrong"), {"problems": [PROBLEM]})
    conclusions, _, _ = ask(*wrong, *wrong, *wrong)
    assert len(fake_claude.requests) <= 6
    assert [p.statement for p in conclusions.open_problems] == ["Price does not matter"]


@pytest.mark.parametrize("prompt", [SYSTEM_PROMPT, CHECK_PROMPT])
def test_prompts_hold_no_figures(prompt):
    """A figure in a prompt would be a fact about one set of data, given away in advance."""
    assert not any(character.isdigit() for character in prompt)
