import pandas as pd
import pytest

from competesignal.comparison import band_labels, compare
from competesignal.config import ComparisonSettings
from competesignal.insights import Finding, Insights, check_figures, fill_figures

SETTINGS = ComparisonSettings(
    min_competitor_lines=2, min_our_lines=2, price_bands=[-0.1, 0.1, 0.3], review_above=0.1
)


def data():
    ours = pd.DataFrame(
        {
            "country": ["AU"] * 6 + ["HK"],
            "currency": ["AUD"] * 6 + ["HKD"],
            "product_line": ["Burglary"] * 7,
            "sme_size_band": ["Small"] * 7,
            "net_premium": [80.0, 85.0, 100.0, 105.0, 150.0, 160.0, 999.0],
            "status": ["Bound", "Bound", "Bound", "Lapsed", "Lapsed", "Quoted", "Bound"],
        }
    )
    competitors = pd.DataFrame(
        {
            "country": ["AU", "AU", "AU", "HK"],
            "product_line": ["Burglary"] * 4,
            "premium_net": [90.0, 110.0, 5000.0, 500.0],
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
