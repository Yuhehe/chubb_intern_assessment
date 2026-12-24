import pandas as pd
import pytest
from conftest import ROOT

from competesignal.definitions.product_lines import OUR_PRODUCT_LINES, definitions_prompt
from competesignal.tables.master import (
    MasterDataError,
    baseline,
    definition_mismatches,
    join_and_check,
    load_master,
)


def small_data():
    quotes = pd.DataFrame({"quote_id": ["Q1", "Q2"], "country": ["AU", "HK"]})
    coverages = pd.DataFrame(
        {
            "coverage_id": ["C1", "C2", "C3", "C4"],
            "quote_id": ["Q1", "Q1", "Q2", "Q2"],
            "product_line": ["Burglary", "Property / Fire", "Burglary", "Burglary"],
            "quoted_premium": [110.0, 220.0, 300.0, 500.0],
            "net_premium": [100.0, 200.0, 300.0, 500.0],
            "tax_amount": [10.0, 20.0, 0.0, 0.0],
            "status": ["Bound", "Quoted", "Lapsed", "Bound"],
        }
    )
    return quotes, coverages


def test_baseline_matches_hand_calculation():
    table = baseline(join_and_check(*small_data()), ["country", "product_line"])
    rows = table.set_index(["country", "product_line"])
    hk = rows.loc[("HK", "Burglary")]
    assert (hk.lines, hk.bound, hk.lapsed, hk.open) == (2, 1, 1, 0)
    assert hk.bind_rate_all == hk.bind_rate_closed == 0.5
    assert hk.median_net_premium == 400
    fire = rows.loc[("AU", "Property / Fire")]
    assert fire.open == 1 and fire.bind_rate_all == 0
    assert pd.isna(fire.bind_rate_closed)  # Nothing closed yet, so there is no rate.


def test_no_median_across_currencies():
    table = baseline(join_and_check(*small_data()), ["product_line"])
    assert "median_net_premium" not in table


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("product_line", "Cyber", "unknown product lines"),
        ("status", "Won", "unknown statuses"),
        ("quote_id", "Q9", "without a matching quote"),
        ("coverage_id", "C2", "duplicate coverage_id"),
        ("net_premium", 110.0, "net_premium"),
    ],
)
def test_bad_data_is_rejected(column, value, message):
    quotes, coverages = small_data()
    coverages.loc[0, column] = value
    with pytest.raises(MasterDataError, match=message):
        join_and_check(quotes, coverages)


def test_real_workbook():
    """Counts and rates from a separate, one-off count of the workbook."""
    lines = load_master(ROOT / "business_package_quote_master_data.xlsx")
    assert definition_mismatches(lines) == []
    table = baseline(lines, ["product_line"]).set_index("product_line")
    assert table["lines"].sum() == 34010
    assert table["lines"].to_dict() == {
        "Property / Fire": 15496,
        "Workmen's Compensation": 4580,
        "Burglary": 4678,
        "Public Liability": 4644,
        "Business Interruption": 4612,
    }
    assert table["bind_rate_all"].round(3).to_dict() == {
        "Property / Fire": 0.352,
        "Workmen's Compensation": 0.391,
        "Burglary": 0.418,
        "Public Liability": 0.420,
        "Business Interruption": 0.400,
    }


def test_prompt_lists_every_product_line_and_other():
    prompt = definitions_prompt()
    assert all(f"- {line.value}\n" in prompt for line in OUR_PRODUCT_LINES)
    assert "- Other\n" in prompt
