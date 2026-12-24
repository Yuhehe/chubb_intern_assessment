from datetime import date

import pytest

from competesignal.reading.extraction import ExtractedDocument, Extraction, Problem
from competesignal.tables.competitor_lines import build_lines, to_table
from competesignal.tables.normalize import parse_amount, parse_date, parse_percent


@pytest.mark.parametrize(
    ("printed", "value"),
    [
        ("HKD 13,900", 13900),
        ("AUD1,000,000", 1000000),
        ("AUD 1,000 Each and Every Loss", 1000),
        ("MYR 2,500.50", 2500.5),
        ("ＨＫＤ １，０００", 1000),
        ("AUD 1.5 million", None),
        ("HKD 10萬", None),
        ("MYR 1.500", None),
        ("AUD 1,000 or 2,000", None),
        ("Nil", None),
    ],
)
def test_amounts(printed, value):
    assert parse_amount(printed) == value


@pytest.mark.parametrize(
    "printed", ["2026-10-01", "01/10/2026", "1 Oct 2026", "1 October 2026", "2026年10月1日"]
)
def test_dates_put_the_day_first(printed):
    assert parse_date(printed) == date(2026, 10, 1)


def test_unclear_dates_and_rates_stay_empty():
    assert parse_date("next Monday") is None
    assert parse_date("31/02/2026") is None
    assert parse_percent("10%") == 10 and parse_percent("GST") is None


def extraction(problems=(), tax_rate="10%", **changes):
    line = {
        "insurer": "Opera House Mutual",
        "insured_name": "Jade Foods",
        "broker_name": "",
        "country": "AU",
        "industry_text": "cafe",
        "industry_label": "Food & Beverage Service",
        "product_text": "Burglary",
        "product_line": "Burglary",
        "currency": "AUD",
        "premium": "AUD 1,100",
        "premium_tax": "not_stated",
        "limit": "AUD 5,000",
        "deductible": "AUD 100",
        "effective_date": "01/10/2026",
        "expiry_date": "",
        **changes,
    }
    answer = ExtractedDocument(
        doc_type="single_quote",
        policy_number="",
        previous_policy_number="",
        renewal_due_date="",
        tax_name="",
        tax_rate=tax_rate,
        total_before_tax="",
        total_payable="",
        lines=[line],
    )
    return Extraction(
        source_file="a.txt", method="text", model="m", answer=answer, problems=list(problems)
    )


def test_premium_is_compared_before_tax():
    inclusive, exclusive, not_stated = build_lines(
        [extraction(premium_tax=basis) for basis in ("inclusive", "exclusive", "not_stated")]
    )
    assert inclusive.premium == 1100 and inclusive.premium_net == pytest.approx(1000)
    assert exclusive.premium_net == not_stated.premium_net == 1100
    [unknown] = build_lines([extraction(premium_tax="inclusive", tax_rate="")])
    assert unknown.premium_net is None and not unknown.price_is_comparable


def test_only_price_problems_exclude_a_line_from_the_comparison():
    date_problem = Problem(line=1, field="effective_date", message="missing")
    [line] = build_lines([extraction([date_problem])])
    assert line.check_status == "needs_review" and line.price_is_comparable
    price_problem = Problem(line=1, field="premium", message="not found")
    assert not build_lines([extraction([price_problem])])[0].price_is_comparable
    assert not build_lines([extraction(currency="HKD")])[0].price_is_comparable
    assert not build_lines([extraction(product_line="Other")])[0].price_is_comparable
    assert not build_lines([extraction(premium="AUD 0")])[0].price_is_comparable


def test_one_insurer_gets_one_spelling():
    lines = build_lines([extraction(insurer="OPERA HOUSE MUTUAL"), extraction()])
    assert {line.insurer for line in lines} == {"Opera House Mutual"}
    assert len(to_table(lines)) == 2
