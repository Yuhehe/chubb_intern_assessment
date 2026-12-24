import pytest

from competesignal.reading.evidence import OcrEvidence, TextEvidence
from competesignal.reading.extraction import ExtractedDocument
from competesignal.reading.extraction import find_problems as find_problems_with
from competesignal.reading.regex_check import compare, read_with_patterns

TEXT = """Egg Tart Insurance Group
RENEWAL NOTICE
Policy No.: POL-1
Previous Policy No.: POL-1-PY
Renewal Due Date: 2027-08-20
Period of Insurance: 2026-09-19 to 2027-09-19 (both dates inclusive)
Insured: Jade Foods Ltd
Business: runs several
restaurants

SECTION 1 - PROPERTY / FIRE
  Total      AUD 5,000,000
Excess: AUD 1,000 Annual Aggregate
Premium: AUD 21,200

SECTION 2 - BURGLARY
  Total      AUD 500,000
Excess: AUD 2,500 Per Event
Premium: AUD 8,900
Total Base Premium: AUD 30,100
GST (10%): AUD 3,010
Total Premium Due: AUD 33,125
Produced by: ABC Brokers
"""


def find_problems(answer, text):
    return [str(problem) for problem in find_problems_with(answer, TextEvidence(text))]


def line(**changes):
    return {
        "insurer": "Egg Tart Insurance Group",
        "insured_name": "Jade Foods Ltd",
        "broker_name": "ABC Brokers",
        "country": "AU",
        "industry_text": "runs several restaurants",
        "industry_label": "Food & Beverage Service",
        "product_text": "PROPERTY / FIRE",
        "product_line": "Property / Fire",
        "currency": "AUD",
        "premium": "AUD 21,200",
        "premium_tax": "exclusive",
        "limit": "AUD 5,000,000",
        "deductible": "AUD 1,000",
        "effective_date": "2026-09-19",
        "expiry_date": "2027-09-19",
        **changes,
    }


def answer(lines=None, **changes):
    burglary = line(
        product_text="BURGLARY",
        product_line="Burglary",
        premium="AUD 8,900",
        limit="AUD 500,000",
        deductible="AUD 2,500",
    )
    return ExtractedDocument(
        **{
            "doc_type": "renewal_notice",
            "policy_number": "POL-1",
            "previous_policy_number": "POL-1-PY",
            "renewal_due_date": "2027-08-20",
            "tax_name": "GST",
            "tax_rate": "10%",
            "total_before_tax": "AUD 30,100",
            "total_payable": "AUD 33,125",
            "lines": [line(), burglary] if lines is None else lines,
            **changes,
        }
    )


def test_correct_answer_has_no_problems():
    # "runs several restaurants" is split over two lines in the text and must still be found.
    assert find_problems(answer(), TEXT) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"premium": "AUD 1,200"}, "line 1 premium: not found"),  # Part of 21,200
        ({"premium": "AUD 21,20"}, "line 1 premium: not found"),
        ({"insurer": "Egg Tart Insurance Grp"}, "line 1 insurer: not found"),
        ({"limit": ""}, "line 1 limit: missing"),
        ({"product_line": "Other"}, "not one of our product lines"),
        ({"premium": "AUD 33,125"}, "premium: lines add up to"),
    ],
)
def test_wrong_line_values_are_flagged(changes, message):
    good = answer().lines[1]
    problems = find_problems(answer([line(**changes), good]), TEXT)
    assert any(message in problem for problem in problems), problems


def test_missing_line_and_repeated_line_are_flagged():
    assert any("add up" in problem for problem in find_problems(answer([line()]), TEXT))
    assert any("more than once" in p for p in find_problems(answer([line(), line()]), TEXT))
    assert find_problems(answer([]), TEXT)[0] == "lines: no coverage lines found"


def test_same_cover_from_several_insurers_is_fine_in_a_roundup():
    quotes = [line(premium="AUD 21,200"), line(premium="AUD 8,900")]
    roundup = answer(quotes, doc_type="broker_roundup")
    assert find_problems(roundup, TEXT) == []


def test_patterns_agree_with_a_correct_answer():
    compared, differences = compare(answer(), read_with_patterns(TEXT))
    assert compared == 26 and differences == []


def test_patterns_catch_swapped_policy_numbers_and_dates():
    swapped = answer(
        policy_number="POL-1-PY", previous_policy_number="POL-1", renewal_due_date="2027-09-19"
    )
    # Every value is printed in the document, so only this comparison can catch the mix-up.
    assert find_problems(swapped, TEXT) == []
    assert len(compare(swapped, read_with_patterns(TEXT))[1]) == 3


def test_patterns_skip_other_layouts():
    assert read_with_patterns("Product: Burglary\nPremium: AUD 1") is None


def test_ocr_text_allows_small_errors_in_names_but_not_in_amounts():
    evidence = OcrEvidence(
        ["受保人：海港食品有限公司", "Workmen's", "Compensation", "HKD", "13,900"]
    )
    assert evidence.has_name("海港食品有限公叵")  # One character differs
    assert not evidence.has_name("Another Company Ltd")
    assert evidence.has_name("Workmen's Compensation")
    assert OcrEvidence(["BarrierReef Mutúal"]).has_name("Barrier Reef Mutual")
    assert evidence.has_value("HKD 13,900")  # Currency in another table column
    assert not evidence.has_value("HKD 3,900")
    assert not evidence.has_value("HKD 13,800")


def test_neighbouring_ocr_pieces_are_not_joined_into_one_number():
    assert not OcrEvidence(["13", "900"]).has_value("13900")
