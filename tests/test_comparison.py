import pandas as pd
import pytest

from competesignal.comparison import band_labels, compare
from competesignal.config import ComparisonSettings
from competesignal.insights import Finding, Insights, check_figures, fill_figures

SETTINGS = ComparisonSettings(
    min_competitor_lines=2,
    min_industry_lines=2,
    min_our_lines=2,
    price_bands=[-0.1, 0.1, 0.3],
    review_above=0.1,
    as_of="2026-12-23",
)


def data():
    ours = pd.DataFrame(
        {
            "country": ["AU"] * 6 + ["HK"],
            "currency": ["AUD"] * 6 + ["HKD"],
            "product_line": ["Burglary"] * 7,
            "sme_size_band": ["Small"] * 7,
            "channel": ["Web"] * 7,
            "industry_label": ["Retail Trade"] * 7,
            "coverage_limit": [1000] * 7,
            "tax_amount": [1.0] * 7,
            "quote_id": list("ABCDEFG"),
            "quote_valid_until": ["2026-12-31"] * 7,
            "net_premium": [80.0, 85.0, 100.0, 105.0, 150.0, 160.0, 999.0],
            "status": ["Bound", "Bound", "Bound", "Lapsed", "Lapsed", "Quoted", "Bound"],
        }
    )
    competitors = pd.DataFrame(
        {
            "country": ["AU", "AU", "AU", "HK"],
            "product_line": ["Burglary"] * 4,
            "premium_net": [90.0, 110.0, 5000.0, 500.0],
            "industry_label": ["Retail Trade"] * 4,
            "limit": [1000] * 4,
            "tax_basis": ["exclusive"] * 4,
            "source_file": ["a", "b", "c", "d"],
            "price_is_comparable": [True, True, False, True],
        }
    )
    return ours, competitors


def test_figures_match_hand_calculation():
    comparison, review = compare(*data(), SETTINGS)
    hk, au = sorted(comparison.positions, key=lambda p: p.country, reverse=True)
    assert au.competitor_median == 100 and au.competitor_lines == 2  # Without the unsafe price
    assert au.gap == pytest.approx(0.025)
    assert not hk.enough_data and hk.gap is None  # Only one competitor line
    assert comparison.compared_lines == 6
    assert [band.lines for band in comparison.bands] == [2, 2, 0, 2]
    assert [band.bind_rate for band in comparison.bands] == [1, 0.5, None, 0]
    assert review["net_premium"].tolist() == [160]  # Open, and more than 10% dearer
    texts = {metric.id: metric.text for metric in comparison.metrics}
    assert texts["position.AU.burglary.gap"] == "2.5% dearer"
    ids = [metric.id for metric in comparison.metrics]
    assert len(ids) == len(set(ids))


def test_band_names():
    assert band_labels([-0.3, -0.1, 0.1, 0.3]) == [
        "more than 30% cheaper",
        "10% to 30% cheaper",
        "within 10% of competitors",
        "10% to 30% dearer",
        "more than 30% dearer",
    ]


def insights(evidence):
    finding = Finding(title="Price", evidence=evidence, action="Call them", limits="None")
    return Insights(headline="Look at open quotes", findings=[finding])


@pytest.mark.parametrize("text", ["{{nope}}", "It is 42%", "{our_lines}", "{{our_lines"])
def test_invented_figures_are_rejected(text):
    with pytest.raises(ValueError):
        check_figures(insights(text), {"our_lines"})


def test_figures_are_filled_in_by_code():
    comparison, _ = compare(*data(), SETTINGS)
    answer = insights("We have {{our_lines}} lines.")
    check_figures(answer, {metric.id for metric in comparison.metrics})
    assert fill_figures(answer, comparison).findings[0].evidence == "We have 7 lines."


def test_benchmark_allows_for_the_industry():
    ours, competitors = data()
    competitors = pd.DataFrame(
        {
            "country": "AU",
            "product_line": "Burglary",
            "premium_net": [50.0, 50.0, 100.0, 100.0, 100.0, 200.0, 200.0, 999.0],
            "industry_label": [*["IT"] * 2, *["Retail Trade"] * 3, *["Construction"] * 2, "Rare"],
            "limit": 1000,
            "tax_basis": "exclusive",
            "source_file": list("abcdefgh"),
            "price_is_comparable": True,
        }
    )
    ours = ours[ours["country"] == "AU"].assign(
        industry_label=["IT", "Construction", "Rare", "Unknown", "Construction", "IT"],
        net_premium=[100.0, 200.0, 100.0, 100.0, 100.0, 100.0],
    )
    comparison, review = compare(ours, competitors, SETTINGS)
    assert comparison.industries == {"IT": 0.5, "Retail Trade": 1.0, "Construction": 2.0}
    # 100 is twice what competitors ask from an IT client, and half of what a builder pays.
    # One line is too few for "Rare", so that industry is not adjusted for.
    assert [band.lines for band in comparison.bands] == [1, 3, 0, 2]
    assert review["gap"].tolist() == [1.0]


def test_checks_compare_cheaper_and_dearer_lines():
    comparison, _ = compare(*data(), SETTINGS)
    first = comparison.checks[0]
    assert (first.cheaper, first.close, first.dearer) == (1.0, 0.5, 0.0)
    assert first.holds is True
    names = [check.name for check in comparison.checks]
    assert "Same limit as the competitor" in names and "Industry: Retail Trade" in names


def test_quotes_that_are_still_valid_come_first():
    ours, competitors = data()
    ours["status"] = "Quoted"
    ours["quote_valid_until"] = ["2026-12-31"] * 4 + ["2026-12-23", "2026-12-22", "2026-12-31"]
    comparison, review = compare(ours, competitors, SETTINGS)
    assert review["net_premium"].tolist() == [150, 160]  # The dearer one has expired
    texts = {metric.id: metric.text for metric in comparison.metrics}
    assert (texts["review_valid"], texts["review_expired"]) == ("1", "1")
