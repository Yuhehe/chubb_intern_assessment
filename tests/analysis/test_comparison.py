import numpy as np
import pandas as pd
import pytest

from competesignal.analysis.comparison import band_labels, compare
from competesignal.config import ComparisonSettings
from competesignal.reporting.insights import Finding, Insights, check_figures, fill_figures

SETTINGS = ComparisonSettings(
    min_competitor_lines=2,
    min_industry_lines=2,
    min_our_lines=2,
    price_bands=[-0.1, 0.1, 0.3],
    review_above=0.1,
    match_days=30,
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
    assert fill_figures(answer, comparison.metrics).findings[0].evidence == "We have 7 lines."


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


def test_bind_rate_is_counted_in_every_way():
    ours, competitors = data()
    ours = ours[ours["country"] == "AU"].assign(
        # Quote A holds a bound line and an open one that is still valid. B has expired.
        quote_id=["A", "B", "C", "C", "D", "A"],
        quote_valid_until=["2026-12-31", "2026-12-01", *["2026-12-31"] * 4],
        status=["Bound", "Quoted", "Bound", "Bound", "Lapsed", "Quoted"],
    )
    comparison, _ = compare(ours, competitors, SETTINGS)
    found = {view.name: (view.accepted, view.total) for view in comparison.bind_rates}
    assert found == {
        "Coverage lines, all": (3, 6),
        "Coverage lines, bound or lapsed only": (3, 4),
        "Coverage lines, expired ones count as lost": (3, 5),
        "Quotes with at least one line bound": (2, 4),
        "Quotes with at least one line bound, no line still open": (1, 2),
        "Quotes with every line bound": (1, 4),
        "Premium, before tax": (None, None),
    }
    premium = comparison.bind_rates[-1]
    assert premium.by_country["AU"] == pytest.approx((80 + 100 + 105) / 680)
    lines = comparison.bind_rates[0]
    # Cheaper: 80 and 85. Close: 100 and 105. Dearer: 150 and 160.
    assert (lines.cheaper, lines.close, lines.dearer) == (0.5, 1.0, 0.0)


LEVEL = {"AU": 100.0, "HK": 200.0}
FACTOR = {"IT": 0.78, "Finance": 0.83, "Retail": 0.95, "Health": 1.05, "Food": 1.1, "Build": 1.29}


def competitor_sample(counts):
    """Premiums made from the levels and factors above, with some chance added."""
    rows = [
        (country, industry)
        for country, numbers in counts.items()
        for industry, number in zip(FACTOR, numbers, strict=True)
        for _ in range(number)
    ]
    sample = pd.DataFrame(rows, columns=["country", "industry_label"])
    return sample.assign(
        product_line="Burglary",
        premium_net=true_premium(sample)
        * np.exp(np.random.default_rng(0).normal(0, 0.05, len(sample))),
        limit=1000,
        tax_basis="exclusive",
        source_file=[f"{number}.pdf" for number in range(len(sample))],
        price_is_comparable=True,
    )


def true_premium(lines):
    return lines["country"].map(LEVEL) * lines["industry_label"].map(FACTOR)


def test_benchmark_does_not_depend_on_the_mix_of_industries():
    """Cheap industries are 70% of the HK documents and 30% of the AU ones."""
    competitors = competitor_sample({"HK": [28, 24, 18, 12, 10, 8], "AU": [8, 10, 12, 18, 24, 28]})
    medians = competitors.groupby("country")["premium_net"].median()
    assert medians["HK"] / medians["AU"] < 1.8  # The plain medians are misled: the truth is 2.
    ours, _ = data()
    ours = ours.assign(country=["AU"] * 3 + ["HK"] * 4, industry_label=[*FACTOR, "IT"])
    ours["net_premium"] = true_premium(ours)
    comparison, _ = compare(ours, competitors, SETTINGS)
    average = np.exp(np.log(list(FACTOR.values())).mean())
    expected = {industry: factor / average for industry, factor in FACTOR.items()}
    assert comparison.industries == pytest.approx(expected, rel=0.03)
    assert [position.gap for position in comparison.positions] == pytest.approx([0, 0], abs=0.03)


def test_benchmark_is_tested_on_documents_it_has_not_seen():
    comparison, _ = compare(
        data()[0], competitor_sample({"AU": [15] * 6, "HK": [15] * 6}), SETTINGS
    )
    test = comparison.benchmark
    assert test.unseen == pytest.approx(test.seen, abs=0.01)  # Not just a fit to this sample
    assert test.unseen < 0.05
    assert test.unseen_without_industry > 0.1
    assert test.unseen_shuffled_industries > 0.1
    assert test.shuffles_as_good == 0
    assert "makes the benchmark better, and not by chance" in test.verdict


def test_verdict_on_the_industry_factor_follows_the_data():
    """Here the industry makes no difference to the premium, so the page must not claim it does."""
    competitors = competitor_sample({"AU": [15] * 6, "HK": [15] * 6})
    competitors["premium_net"] /= competitors["industry_label"].map(FACTOR)
    test = compare(data()[0], competitors, SETTINGS)[0].benchmark
    assert test.shuffles_as_good > 2
    assert "no clear sign" in test.verdict


def test_tax_and_open_lines_are_reported_as_facts():
    ours, competitors = data()
    ours["tax_amount"] = ours["net_premium"] / 10
    ours["quote_id"] = list("AAABCDE")
    competitors["tax_basis"] = ["exclusive", "not_stated", "exclusive", "exclusive"]
    comparison, _ = compare(ours, competitors, SETTINGS)
    (au,) = comparison.countries
    assert au.our_tax == pytest.approx(0.1)
    assert au.with_our_tax == pytest.approx(1.1 * (1 + au.before_tax) - 1)
    assert au.competitor_tax == {"exclusive": 1, "not_stated": 1}  # Without the unsafe price
    assert comparison.lines_per_quote == (1, 3)
    assert comparison.open_share == pytest.approx(1 / 7)
