"""Write the results to one HTML file that opens without a server or a network."""

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, PackageLoader, StrictUndefined
from pydantic import BaseModel

from competesignal.analysis.clients import ClientView
from competesignal.analysis.comparison import Comparison
from competesignal.analysis.factors import Factors
from competesignal.analysis.pricing import Pricing, than_competitors
from competesignal.definitions.product_lines import OUR_PRODUCT_LINES
from competesignal.reporting.insights import Conclusions

REVIEW_COLUMNS = {
    "quote_id": "Quote",
    "insured_name": "Client",
    "country": "Country",
    "product_line": "Product",
    "industry_label": "Industry",
    "gap": "Dearer by",
    "still_valid": "Still valid",
    "quote_valid_until": "Valid until",
    "status": "Status",
    "assigned_sales_rep": "Sales rep",
    "currency": "Currency",
    "net_premium": "Our premium",
    "competitor_benchmark": "Competitor benchmark",
}
ADVICE_COLUMNS = {
    "quote_id": "Quote",
    "insured_name": "Client",
    "country": "Country",
    "product_line": "Product",
    "quote_valid_until": "Valid until",
    "assigned_sales_rep": "Sales rep",
    "currency": "Currency",
    "net_premium": "Our premium",
    "competitor_benchmark": "Competitor benchmark",
    "gap": "Dearer by",
    "least_cut": "Smallest cut",
    "suggested_cut": "Suggested cut",
    "suggested_premium": "Suggested premium",
    "usual_premium": "Our usual premium",
    "coverage_limit": "Limit",
    "deductible": "Deductible",
    "claims_count_prior_3yrs": "Claims, 3 years",
    "check_claims_first": "Check claims first",
    "close_call": "Close to range",
}
COMPETITOR_COLUMNS = {
    "insurer": "Insurer",
    "insured_name": "Client",
    "country": "Country",
    "product_line": "Product",
    "industry_label": "Industry",
    "currency": "Currency",
    "premium_net": "Premium before tax",
    "tax_basis": "Tax in document",
    "limit": "Limit",
    "deductible": "Deductible",
    "effective_date": "Start",
    "expiry_date": "End",
    "renewal_due_date": "Renewal due",
    "broker_name": "Broker",
    "policy_number": "Policy",
    "previous_policy_number": "Previous policy",
    "source_file": "Document",
    "check_status": "Check",
    "check_notes": "To review",
}


_YES_NO = {True: "Yes", False: "No"}


class StepCost(BaseModel):
    """Tokens and cost of one step that uses an LLM."""

    step: str
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float  # Paid in this run
    full_cost_usd: float  # Cost without the cache
    unpriced_calls: int = 0


class ReadingSummary(BaseModel):
    """What happened to the competitor documents."""

    found: int
    selected: int
    read: int
    reread: int
    failures: list[str]
    costs: list[StepCost]


def write_report(
    path: Path,
    *,
    insights: Conclusions,
    comparison: Comparison,
    clients: ClientView,
    pricing: Pricing,
    factors: Factors,
    advice: pd.DataFrame,
    review: pd.DataFrame,
    competitors: pd.DataFrame,
    reading: ReadingSummary,
    costs: list[StepCost],
    review_above: float,
) -> None:
    environment = Environment(
        loader=PackageLoader("competesignal.reporting"), autoescape=True, undefined=StrictUndefined
    )
    environment.filters["percent"] = lambda value: f"{value:.1%}"
    environment.filters["signed_percent"] = lambda value: f"{value:+.1%}"
    environment.filters["than_competitors"] = than_competitors
    page = environment.get_template("report.html.j2").render(
        created=datetime.now().strftime("%d %B %Y, %H:%M"),
        insights=insights,
        comparison=comparison,
        clients=clients,
        pricing=pricing,
        factors=factors,
        advice=_table(
            advice.assign(
                check_claims_first=advice["check_claims_first"].map(_YES_NO),
                close_call=advice["close_call"].map(_YES_NO),
            ),
            ADVICE_COLUMNS,
        ),
        reading=reading,
        costs=costs,
        review_above=review_above,
        to_review=int((competitors["check_status"] == "needs_review").sum()),
        largest_rate=max((band.bind_rate or 0 for band in comparison.bands), default=0) or 1,
        largest_gap=max((abs(p.gap) for p in comparison.positions if p.gap is not None), default=0)
        or 1,
        countries=sorted({position.country for position in comparison.positions}),
        products=[line.value for line in OUR_PRODUCT_LINES],
        still_valid=int(review["still_valid"].sum()),
        review=_table(
            review.assign(still_valid=review["still_valid"].map(_YES_NO)),
            REVIEW_COLUMNS,
        ),
        competitors=_table(competitors, COMPETITOR_COLUMNS),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def _table(data: pd.DataFrame, columns: dict[str, str]) -> dict[str, Any]:
    """Columns and rows for the filterable tables in the page."""
    rows = data[list(columns)].astype(object).where(data[list(columns)].notna(), None)
    return {"keys": list(columns), "names": list(columns.values()), "rows": rows.values.tolist()}
