import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from competesignal.analysis.clients import with_client
from competesignal.analysis.folds import client_folds
from competesignal.analysis.pricing import against_usual, study_prices
from competesignal.config import ComparisonSettings, PricingSettings, load_settings
from competesignal.tables.master import load_master

COMPARISON = ComparisonSettings(
    min_competitor_lines=1,
    min_industry_lines=1,
    min_our_lines=20,
    price_bands=[-0.1, 0.1, 0.2],
    review_above=0.1,
    match_days=30,
    as_of="2026-12-23",
)


def ours(accepted, open_lines=()):
    """100 decided lines for each price. `accepted`: how many of them were bound."""
    rows = [
        (price, "Bound" if number < bound else "Lapsed", "2026-12-31", 0)
        for price, bound in accepted.items()
        for number in range(100)
    ]
    lines = pd.DataFrame(
        [*rows, *open_lines],
        columns=["net_premium", "status", "quote_valid_until", "loss_ratio_pct_prior"],
    )
    return lines.assign(
        quote_id=[f"Q{number}" for number in lines.index],
        coverage_id=[f"C{number}" for number in lines.index],
        insured_name=[f"Client {number % 40}" for number in lines.index],
        assigned_sales_rep="Kevin",
        country="HK",
        currency="HKD",
        product_line="Burglary",
        industry_label="Retail Trade",
        coverage_limit=1000,
        deductible=10,
        commission_pct=0,
        claims_count_prior_3yrs=0,
    )


# 100 is the usual premium. A lower price wins nobody, a higher one costs clients.
ACCEPTED = {80: 70, 90: 70, 100: 70, 110: 50, 125: 20}


@pytest.mark.parametrize(("other_costs", "target"), [([0.0], 0.0), ([0.81], 0.08)])
def test_target_matches_hand_calculation(other_costs, target):
    """Between 100 and 110 the bind rate is 70% - 2x and the margin 1 - costs + x."""
    view, _ = study_prices(
        ours(ACCEPTED), COMPARISON, PricingSettings(near_best=0.95, other_costs=other_costs)
    )
    assert view.target == pytest.approx(target)
    assert view.target_low <= view.target <= view.target_high


def test_only_dear_quotes_that_are_open_and_valid_get_a_lower_premium():
    """The target is 100. From 96 to 102 the profit stays above 95.5% of the best."""
    open_lines = [
        (125.0, "Quoted", "2026-12-31", 0),
        (125.0, "Quoted", "2026-12-01", 0),  # Expired
        (103.0, "Quoted", "2026-12-31", 0),  # Just above the range
        (102.0, "Quoted", "2026-12-31", 0),  # Within the range
        (120.0, "Submitted", "2026-12-31", 150),  # Would lose money if past claims repeat
    ]
    view, advice = study_prices(
        ours(ACCEPTED, open_lines), COMPARISON, PricingSettings(near_best=0.955, other_costs=[0.0])
    )
    assert (view.range_low, view.range_high) == pytest.approx((-0.04, 0.02))
    assert advice["net_premium"].tolist() == [125, 120, 103]
    assert advice["suggested_premium"].tolist() == [100, 100, 100]
    assert advice["suggested_cut"].tolist() == pytest.approx([0.2, 1 / 6, 3 / 103])
    assert advice["least_cut"].tolist() == pytest.approx([1 - 102 / 125, 0.15, 1 / 103])
    assert advice["check_claims_first"].tolist() == [False, True, False]


def test_no_cut_is_suggested_when_price_makes_no_difference():
    lines = ours(dict.fromkeys(ACCEPTED, 50), [(125.0, "Quoted", "2026-12-31", 0)])
    view, advice = study_prices(
        lines, COMPARISON, PricingSettings(near_best=0.95, other_costs=[0.0])
    )
    assert view.target == pytest.approx(0.25)  # The highest price seen
    assert view.cuts == [] and advice.empty
    assert view.rise.suggested < 0  # Dearer quotes sell as well, so the cheap ones should go up.


def test_result_follows_the_data_when_lower_prices_keep_winning():
    """The opposite of our workbook: each step below the usual premium wins more clients."""
    lines = ours({70: 95, 85: 75, 100: 40, 115: 15, 130: 5})
    view, _ = study_prices(lines, COMPARISON, PricingSettings(near_best=0.95, other_costs=[0.0]))
    below = view.pairs[0]
    assert below.matters and below.share > 0.6
    assert view.target < 0 and view.range_high < 0


def test_real_workbook():
    settings = load_settings(ROOT / "config.toml")
    lines = load_master(ROOT / "business_package_quote_master_data.xlsx")
    view, advice = study_prices(lines, settings.comparison, settings.pricing)
    below, above = view.pairs
    assert not below.matters  # Below the usual premium, the cheaper quote wins no more often.
    assert above.matters and above.share > 0.6
    assert (advice["suggested_premium"] < advice["net_premium"]).all()

    # Worked out without a fifth of the clients, the target is still good for them.
    assert len(view.folds) == 5
    assert min(fold.share_of_best for fold in view.folds) > 0.9
    assert sum(fold.lines for fold in view.folds) == sum(step.lines for step in view.steps)

    # The top of the range has a margin. Only quotes below its upper end are close calls.
    low, high = view.range_high_between
    assert low <= view.range_high <= high
    assert advice["close_call"].equals(advice["above"] <= high)
    assert 0 < view.close_calls < len(advice)


def test_folds_show_a_target_that_does_not_suit_the_clients_left_out():
    """One group of clients buys at any price, up to 125. The others stop buying above 100."""
    lines = ours(ACCEPTED)
    any_price = client_folds(with_client(lines)["client"])[0]
    lines["status"] = np.where(any_price | (lines["net_premium"] <= 100), "Bound", "Lapsed")
    few = COMPARISON.model_copy(update={"min_our_lines": 10})
    view, _ = study_prices(lines, few, PricingSettings(near_best=0.95, other_costs=[0.0]))
    assert [fold.target for fold in view.folds] == pytest.approx([0] * 5)
    assert view.folds[0].share_of_best == pytest.approx(100 / 125)
    assert [fold.share_of_best for fold in view.folds[1:]] == pytest.approx([1] * 4)


def test_usual_premium_can_leave_lines_out():
    lines = ours({100: 50, 200: 50})
    known = (lines["net_premium"] == 100).to_numpy()
    assert set(against_usual(lines, 20)["usual_premium"]) == {150}
    assert set(against_usual(lines, 20, learn_from=known)["usual_premium"]) == {100}
    assert against_usual(lines, 101, learn_from=known).empty
