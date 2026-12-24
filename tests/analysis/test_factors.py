import numpy as np
import pytest
from conftest import ROOT

from competesignal.analysis.factors import study_factors, unlinked
from competesignal.config import load_settings
from competesignal.tables.master import load_fields

SETTINGS = load_settings(ROOT / "config.toml").comparison


@pytest.fixture(scope="module")
def fields():
    return load_fields(ROOT / "business_package_quote_master_data.xlsx")


def with_outcome(lines, chance):
    """Give the closed lines a new outcome with this chance of being accepted."""
    bound = np.random.default_rng(3).random(len(lines)) < chance
    closed = lines["status"].isin(["Bound", "Lapsed"])
    new = np.where(bound, "Bound", "Lapsed")
    return lines.assign(status=lines["status"].where(~closed, new))


def test_nothing_is_found_when_the_outcome_is_chance(fields):
    view = study_factors(with_outcome(fields, 0.6), SETTINGS)
    assert view.acceptance == []
    # The flexible model learns clients by heart. Only new clients show that it is all chance.
    assert view.ranking_all.seen > 0.55
    assert view.ranking_all.new == pytest.approx(0.5, abs=0.02)
    assert view.false_alarms < 0.03


def test_a_field_that_nobody_picked_is_found(fields):
    """Both the type of excess and flood cover matter here. Nothing in the code names them."""
    chance = 0.5 + 0.2 * fields["excess_type"].eq("Annual Aggregate")
    chance = chance - 0.15 * fields["premises_flood_indicator"].eq("Yes")
    view = study_factors(with_outcome(fields, chance), SETTINGS)
    assert {link.field for link in view.acceptance} == {"excess type", "premises flood indicator"}
    excess = next(link for link in view.acceptance if link.field == "excess type")
    assert excess.highest == "Annual Aggregate"
    assert excess.high - excess.low == pytest.approx(0.2, abs=0.03)
    assert "deductible" in unlinked(view)
    assert view.folds_with_same_fields == len(view.fold_fields) == 5


def test_real_workbook(fields):
    view = study_factors(fields, SETTINGS)
    # The outcome in another form and the price must not be offered as an explanation.
    assert not {"quote status overall", "days in funnel", "quoted premium"} & set(view.tested)
    assert {"coverage limit", "deductible", "premises flood indicator"} <= set(view.tested)
    # Broker, commission and lead source all repeat the channel, so only one of them is named.
    assert [link.field for link in view.acceptance] == ["channel"]
    assert "broker name" in view.acceptance_same_as
    assert view.ranking_found.new >= view.ranking_all.new - 0.01
    assert view.folds_with_same_fields == 5
    assert view.ranking_found.seen - view.ranking_found.new < 0.01


def test_premium_that_depends_on_the_limit_is_found(fields):
    dearer = np.where(fields["coverage_limit"] >= 5_000_000, 1.3, 1.0)
    lines = fields.assign(net_premium=fields["net_premium"] * dearer)
    link = next(
        link for link in study_factors(lines, SETTINGS).premium if link.field == "coverage limit"
    )
    assert link.highest == "5e+06"
    assert (1 + link.high) / (1 + link.low) == pytest.approx(1.3, abs=0.02)
