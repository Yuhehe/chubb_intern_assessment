import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from competesignal.analysis.clients import client_key, study_clients
from competesignal.config import ComparisonSettings
from competesignal.tables.master import load_master

SETTINGS = ComparisonSettings(
    min_competitor_lines=1,
    min_industry_lines=1,
    min_our_lines=1,
    price_bands=[-0.1, 0.1],
    review_above=0.1,
    match_days=30,
    as_of="2026-12-23",
)


def ours(**changes):
    lines = {
        "coverage_id": ["C1", "C2", "C3", "C4"],
        "quote_id": ["Q1", "Q2", "Q3", "Q4"],
        "insured_name": ["Jade & Sons Company Limited"] * 4,
        "country": ["HK"] * 4,
        "industry_label": ["Retail Trade"] * 4,
        "product_line": ["Burglary"] * 4,
        "currency": ["HKD"] * 4,
        "net_premium": [80.0, 100.0, 120.0, 90.0],
        "coverage_limit": [1000, 1000, 1000, 1000],
        "deductible": [10, 10, 10, 10],
        "status": ["Bound", "Lapsed", "Lapsed", "Quoted"],
        "channel": ["Broker-Assisted", "Mobile App", "Mobile App", "Mobile App"],
        "sme_size_band": ["Small"] * 4,
        "payment_term": ["Annual"] * 4,
        "discount_scheme": [None] * 4,
        "renewal_flag": ["Renewal"] * 4,
        "quote_valid_until": ["2026-12-31"] * 4,
        "period_of_insurance_from": ["2026-10-01", "2026-10-20", "2026-12-20", "2026-10-05"],
    }
    return pd.DataFrame({**lines, **changes})


def theirs(**changes):
    lines = {
        "insured_name": ["JADE AND SONS CO. LTD.", "Jade & Sons Co Ltd"],
        "country": ["HK", "HK"],
        "industry_label": ["Retail Trade", "Construction"],
        "product_line": ["Burglary", "Burglary"],
        "insurer": ["Lion", "Tram"],
        "premium_net": [100.0, 50.0],
        "policy_number": ["POL-1", None],
        "effective_date": ["2026-10-10", "2026-10-10"],
        "expiry_date": ["2027-10-10", None],
        "source_file": ["a.pdf", "b.pdf"],
        "line_no": [1, 1],
        "price_is_comparable": [True, True],
    }
    return pd.DataFrame({**lines, **changes})


@pytest.mark.parametrize(
    "other",
    ["Jade & Sons Company Limited", "JADE and SONS Co. Ltd.", "Jade  &  Sons Co Ltd"],
)
def test_spellings_of_one_client(other):
    assert client_key(other) == "jade and sons co ltd"


def test_different_clients_stay_apart():
    assert client_key("Jade Sons Ltd") != client_key("Jade and Sons Ltd")
    assert client_key("Jade Foods Sdn. Bhd.") == client_key("Jade Foods Sendirian Berhad")
    assert client_key("Jade Foods Pty Ltd") != client_key("Jade Foods Holdings Pty Ltd")


def test_accepted_quotes_are_compared_with_lapsed_ones_of_the_same_client():
    view, _ = study_clients(ours(), theirs(), SETTINGS)
    terms = {term.name: term for term in view.terms}
    assert terms["Lower price"].share == 1  # 80 was accepted, 100 and 120 were not
    assert terms["Through a broker, not online"].share == 1
    assert "Higher limit" not in terms  # All the same, so there is nothing to compare
    expected = np.exp((np.log(80 / 100) + np.log(80 / 120)) / 2) - 1
    assert view.price_difference == pytest.approx(expected)


def test_open_quotes_and_other_clients_are_not_compared():
    other_client = ours(insured_name=["Jade Ltd", *["Opal Ltd"] * 3])
    view, _ = study_clients(other_client, theirs(), SETTINGS)
    assert view.terms == [] and view.price_difference is None
    still_open = ours(status=["Bound", "Quoted", "Submitted", "Quoted"])
    assert study_clients(still_open, theirs(), SETTINGS)[0].terms == []


def test_competitor_price_for_the_same_client():
    view, matches = study_clients(ours(), theirs(), SETTINGS)
    # The builder with the same name is another client. C3 starts too long after the competitor.
    assert matches["coverage_id"].tolist() == ["C1", "C2", "C4"]
    assert set(matches["source_file"]) == {"a.pdf"}
    assert matches["gap"].tolist() == pytest.approx([-0.2, 0.0, -0.1])
    assert [band.lines for band in view.bands] == [1, 2, 0]
    assert [band.bind_rate for band in view.bands] == [1, 0, None]
    assert (view.policy_documents, view.policy_lines, view.policy_lines_also_ours) == (1, 1, 1)


def test_each_of_our_lines_counts_once_against_the_closest_quote():
    competitors = theirs(
        industry_label=["Retail Trade"] * 2, effective_date=["2026-10-10", "2026-10-02"]
    )
    _, matches = study_clients(ours(), competitors, SETTINGS)
    assert matches.set_index("coverage_id")["source_file"].to_dict() == {
        "C1": "b.pdf",
        "C2": "a.pdf",
        "C4": "b.pdf",
    }


def test_no_preference_is_found_when_outcomes_are_shuffled():
    """A term that makes no difference must come out near 50%, also when few quotes have it."""
    lines = load_master(ROOT / "business_package_quote_master_data.xlsx")
    lines = lines[lines["status"].isin(["Bound", "Lapsed"])]
    need = [lines[key] for key in ("country", "insured_name", "industry_label", "product_line")]
    chance = pd.Series(np.random.default_rng(1).random(len(lines)), index=lines.index)
    bound = lines["status"].eq("Bound").groupby(need).transform("sum")
    lines["status"] = np.where(chance.groupby(need).rank() <= bound, "Bound", "Lapsed")
    view, _ = study_clients(lines, theirs(), SETTINGS)
    assert len(view.terms) == 9
    for term in view.terms:
        assert term.share == pytest.approx(0.5, abs=0.04), term.name
