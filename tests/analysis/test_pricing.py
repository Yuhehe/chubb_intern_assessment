import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from competesignal.analysis.clients import with_client
from competesignal.analysis.folds import client_folds
from competesignal.analysis.pricing import study_prices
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


def competitors(*premiums, clients=()):
    """One document for each premium. The benchmark is their median."""
    names = [*clients, *["Somebody else"] * (len(premiums) - len(clients))]
    return pd.DataFrame(
        {
            "source_file": [f"{number}.pdf" for number in range(len(premiums))],
            "insured_name": names,
            "country": "HK",
            "product_line": "Burglary",
            "industry_label": "Retail Trade",
            "premium_net": premiums,
            "price_is_comparable": True,
        }
    )


AT_100 = competitors(100.0)
# Competitors charge 100. A lower price wins nobody, a higher one costs clients.
ACCEPTED = {80: 70, 90: 70, 100: 70, 110: 50, 125: 20}
SIMPLE = PricingSettings(near_best=0.95, other_costs=[0.0])


@pytest.mark.parametrize(("other_costs", "target"), [([0.0], 0.0), ([0.81], 0.08)])
def test_target_matches_hand_calculation(other_costs, target):
    """Between 100 and 110 the bind rate is 70% - 2x and the margin 1 - costs + x."""
    view, _ = study_prices(
        ours(ACCEPTED),
        AT_100,
        COMPARISON,
        PricingSettings(near_best=0.95, other_costs=other_costs),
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
        ours(ACCEPTED, open_lines),
        AT_100,
        COMPARISON,
        PricingSettings(near_best=0.955, other_costs=[0.0]),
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
        lines, AT_100, COMPARISON, PricingSettings(near_best=0.95, other_costs=[0.0])
    )
    assert view.target == pytest.approx(0.25)  # The highest price seen
    assert view.cuts == [] and advice.empty
    assert view.rise.suggested < 0  # Dearer quotes sell as well, so the cheap ones should go up.


def test_result_follows_the_data_when_lower_prices_keep_winning():
    """The opposite of our workbook: each step below competitors wins more clients."""
    lines = ours({70: 95, 85: 75, 100: 40, 115: 15, 130: 5})
    view, _ = study_prices(lines, AT_100, COMPARISON, SIMPLE)
    below = view.pairs[0]
    assert below.matters and below.share > 0.6
    assert view.target < 0 and view.range_high < 0


def test_real_workbook():
    settings = load_settings(ROOT / "config.toml")
    lines = load_master(ROOT / "business_package_quote_master_data.xlsx")
    # Competitors that charge what we usually do, so that the test needs no document.
    alike = lines.groupby(["country", "product_line", "industry_label"], as_index=False)
    theirs = pd.concat([alike["net_premium"].median()] * 2, ignore_index=True)
    theirs = theirs.rename(columns={"net_premium": "premium_net"}).assign(
        source_file=[f"{number}.pdf" for number in theirs.index],
        insured_name="Somebody else",
        price_is_comparable=True,
    )
    view, advice = study_prices(lines, theirs, settings.comparison, settings.pricing)
    below, above = view.pairs
    assert not below.matters  # Below their price, the cheaper quote wins no more often.
    assert above.matters and above.share > 0.6
    assert (advice["suggested_premium"] < advice["net_premium"]).all()

    # Worked out without a fifth of the clients, the target is still good for them.
    assert len(view.folds) == 5
    assert min(fold.share_of_best for fold in view.folds) > 0.9
    assert sum(fold.lines for fold in view.folds) == sum(step.lines for step in view.steps)
    assert [country.name for country in view.countries] == ["AU", "HK", "MY"]

    # The top of the range has a margin. Only quotes below its upper end are close calls.
    low, high = view.range_high_between
    assert low <= view.range_high <= high
    assert advice["close_call"].equals(advice["gap"] <= high)
    assert 0 < view.close_calls < len(advice)


def test_folds_show_a_target_that_does_not_suit_the_clients_left_out():
    """One group of clients buys at any price, up to 125. The others stop buying above 100."""
    lines = ours(ACCEPTED)
    any_price = client_folds(with_client(lines)["client"])[0]
    lines["status"] = np.where(any_price | (lines["net_premium"] <= 100), "Bound", "Lapsed")
    few = COMPARISON.model_copy(update={"min_our_lines": 10})
    view, _ = study_prices(lines, AT_100, few, SIMPLE)
    assert [fold.target for fold in view.folds] == pytest.approx([0] * 5)
    assert view.folds[0].share_of_best == pytest.approx(100 / 125)
    assert [fold.share_of_best for fold in view.folds[1:]] == pytest.approx([1] * 4)


def test_the_target_follows_the_competitors_not_our_own_median():
    """The same quotes, but competitors charge 80. The best price is still 100."""
    open_line = [(125.0, "Quoted", "2026-12-31", 0)]
    lines = ours(ACCEPTED, open_line)
    view, advice = study_prices(lines, competitors(80.0), COMPARISON, SIMPLE)
    assert view.target == pytest.approx(0.25)
    assert advice["competitor_benchmark"].tolist() == [80]
    assert advice["suggested_premium"].tolist() == [100]
    assert advice["usual_premium"].tolist() == [100] and view.advice_above_usual == 1


def test_competitors_that_differ_make_the_target_less_certain():
    """The benchmark is 100 both times, but in one case it depends on who is in the sample."""
    agree, _ = study_prices(ours(ACCEPTED), competitors(*[100.0] * 5), COMPARISON, SIMPLE)
    differ, _ = study_prices(
        ours(ACCEPTED), competitors(70.0, 85.0, 100.0, 115.0, 130.0), COMPARISON, SIMPLE
    )
    assert agree.target == differ.target == pytest.approx(0)
    assert differ.target_high - differ.target_low > agree.target_high - agree.target_low + 0.1


def test_documents_of_the_clients_left_out_are_left_out_too():
    """Three of the five documents are about one client. Without them the benchmark is 100."""
    lines = ours(ACCEPTED)
    few = COMPARISON.model_copy(update={"min_our_lines": 10})
    theirs = competitors(80.0, 80.0, 80.0, 100.0, 100.0, clients=["Client 0"] * 3)
    view, _ = study_prices(lines, theirs, few, SIMPLE)
    without = [
        lines.loc[left_out, "insured_name"].eq("Client 0").any()
        for left_out in client_folds(with_client(lines)["client"])
    ]
    targets = [fold.target for fold in view.folds]
    assert targets == pytest.approx([0 if left_out else 0.25 for left_out in without])
