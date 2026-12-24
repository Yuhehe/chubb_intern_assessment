"""Our own quotes: loading, checking, and the baseline for each product line."""

from pathlib import Path

import pandas as pd

from competesignal.definitions.industries import Industry
from competesignal.definitions.product_lines import DEFINITIONS, OUR_PRODUCT_LINES

QUOTE_COLUMNS = [
    "quote_id",
    "insured_name",
    "country",
    "currency",
    "sme_size_band",
    "channel",
    "industry_label",
    "quote_valid_until",
    "assigned_sales_rep",
    "period_of_insurance_from",
    "renewal_flag",
    "payment_term",
    "discount_scheme",
]
COVERAGE_COLUMNS = [
    "coverage_id",
    "quote_id",
    "product_line",
    "coverage_description",
    "quoted_premium",
    "net_premium",
    "tax_amount",
    "coverage_limit",
    "deductible",
    "commission_pct",
    "claims_count_prior_3yrs",
    "loss_ratio_pct_prior",
    "status",
]
OPEN_STATUSES = ("Quoted", "Submitted")
STATUSES = (*OPEN_STATUSES, "Bound", "Lapsed")


class MasterDataError(ValueError):
    """The workbook does not look the way the pipeline expects."""


def load_master(path: Path) -> pd.DataFrame:
    """Return one row per coverage line, with the quote's country, size, channel and industry."""
    if not path.is_file():
        raise FileNotFoundError(f"Master data workbook not found: {path}")
    try:
        quotes = pd.read_excel(path, sheet_name="Quotes", usecols=QUOTE_COLUMNS)
        coverages = pd.read_excel(path, sheet_name="Coverages", usecols=COVERAGE_COLUMNS)
    except ValueError as error:  # pandas raises this for a missing sheet or column
        raise MasterDataError(f"{path.name}: {error}") from error
    return join_and_check(quotes, coverages)


def load_fields(path: Path) -> pd.DataFrame:
    """Return one row per coverage line with every column of the workbook.

    A line can cover several premises. Numbers are averaged over them. Text that differs between
    them becomes "mixed".
    """
    if not path.is_file():
        raise FileNotFoundError(f"Master data workbook not found: {path}")
    names = ["Quotes", "Coverages", "Risk_Locations"]
    try:
        quotes, coverages, premises = pd.read_excel(path, sheet_name=names).values()
        lines = join_and_check(quotes, coverages)
        premises = premises.drop(columns=["quote_id", "section_number", "country"])
        premises = premises.groupby("coverage_id").agg(_one_value).add_prefix("premises_")
    except (KeyError, ValueError) as error:
        raise MasterDataError(f"{path.name}: {error}") from error
    return lines.merge(premises, left_on="coverage_id", right_index=True, how="left")


def _one_value(values: pd.Series):
    if pd.api.types.is_numeric_dtype(values):
        return values.mean()
    return values.iloc[0] if values.nunique(dropna=False) == 1 else "mixed"


def join_and_check(quotes: pd.DataFrame, coverages: pd.DataFrame) -> pd.DataFrame:
    """Join the two sheets and stop if the data would make the later numbers wrong."""
    problems = []
    if quotes["quote_id"].duplicated().any():
        problems.append("duplicate quote_id in Quotes")
    if coverages["coverage_id"].duplicated().any():
        problems.append("duplicate coverage_id in Coverages")
    if not coverages["quote_id"].isin(quotes["quote_id"]).all():
        problems.append("coverage lines without a matching quote")
    unknown_products = set(coverages["product_line"]) - {line.value for line in OUR_PRODUCT_LINES}
    if unknown_products:
        problems.append(f"unknown product lines: {sorted(map(str, unknown_products))}")
    unknown_statuses = set(coverages["status"]) - set(STATUSES)
    if unknown_statuses:
        problems.append(f"unknown statuses: {sorted(map(str, unknown_statuses))}")
    # Competitor premiums exclude tax, so the comparison relies on net_premium being before tax.
    tax_gap = coverages["quoted_premium"] - coverages["net_premium"] - coverages["tax_amount"]
    if not (tax_gap.abs() < 0.02).all():
        problems.append("quoted_premium is not net_premium + tax_amount on every line")
    if problems:
        raise MasterDataError("; ".join(problems))
    return coverages.merge(quotes, on="quote_id", how="left", validate="many_to_one")


def definition_mismatches(lines: pd.DataFrame) -> list[str]:
    """Product lines whose description in the master data differs from our definition."""
    mismatches = []
    for product, group in lines.groupby("product_line"):
        expected = {
            definition.covers for line, definition in DEFINITIONS.items() if line == product
        }
        if set(group["coverage_description"]) != expected:
            mismatches.append(str(product))
    return mismatches


def unknown_industries(lines: pd.DataFrame) -> list[str]:
    """Industry labels in the master data that the LLM is not offered."""
    known = {industry.value for industry in Industry}
    return sorted(set(lines["industry_label"].dropna()) - known)


def baseline(lines: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Bind rates and premium for each group of our coverage lines.

    `bind_rate_all` counts every line, including those still open.
    `bind_rate_closed` counts only lines that are bound or lapsed.
    The median premium is given only per country, because each country has its own currency.
    """
    flags = lines.assign(
        bound=lines["status"].eq("Bound"),
        lapsed=lines["status"].eq("Lapsed"),
        open=lines["status"].isin(OPEN_STATUSES),
    )
    result = flags.groupby(by, as_index=False).agg(
        lines=("coverage_id", "size"),
        bound=("bound", "sum"),
        lapsed=("lapsed", "sum"),
        open=("open", "sum"),
    )
    if "country" in by:
        medians = lines.groupby(by, as_index=False).agg(
            median_net_premium=("net_premium", "median")
        )
        result = result.merge(medians, on=by, validate="one_to_one")
    result["bind_rate_all"] = result["bound"] / result["lines"]
    # 0/0 gives NaN: a group with nothing closed has no closed bind rate.
    result["bind_rate_closed"] = result["bound"] / (result["bound"] + result["lapsed"])
    return result
