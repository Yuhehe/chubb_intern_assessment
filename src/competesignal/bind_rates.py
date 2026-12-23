"""The bind rate, counted in every reasonable way.

One quote holds one to five coverage lines, each with its own status, and many are still open.
So "how many quotes do we win" has several answers.
"""

import pandas as pd
from pydantic import BaseModel

from competesignal.config import ComparisonSettings


class BindRate(BaseModel):
    name: str
    accepted: int | None = None
    total: int | None = None
    rate: float | None = None
    by_country: dict[str, float]
    # When our price is below, near or above the competitor benchmark
    cheaper: float | None = None
    close: float | None = None
    dearer: float | None = None


def bind_rates(lines: pd.DataFrame, settings: ComparisonSettings) -> list[BindRate]:
    """`lines` are our coverage lines with a benchmark, as made by the comparison."""
    lines = lines.assign(accepted=lines["bound"])
    decided = ~lines["open"]
    quotes = lines.groupby("quote_id").agg(
        country=("country", "first"),
        any_line=("bound", "any"),
        every_line=("bound", "all"),
        open=("open", "any"),
        net_premium=("net_premium", "sum"),
        benchmark=("competitor_benchmark", "sum"),
        enough_data=("enough_data", "all"),
    )
    quotes["gap"] = quotes["net_premium"] / quotes["benchmark"] - 1
    any_line = quotes.assign(accepted=quotes["any_line"])
    return [
        _count("Coverage lines, all", lines, settings),
        _count("Coverage lines, bound or lapsed only", lines[decided], settings),
        _count(
            "Coverage lines, expired ones count as lost",
            lines[decided | ~lines["still_valid"]],
            settings,
        ),
        _count("Quotes with at least one line bound", any_line, settings),
        _count(
            "Quotes with at least one line bound, no line still open",
            any_line[~any_line["open"]],
            settings,
        ),
        _count(
            "Quotes with every line bound", quotes.assign(accepted=quotes["every_line"]), settings
        ),
        # No total: each country has its own currency.
        BindRate(
            name="Premium, before tax",
            by_country={
                country: float(
                    group.loc[group["bound"], "net_premium"].sum() / group["net_premium"].sum()
                )
                for country, group in lines.groupby("country")
            },
        ),
    ]


def _count(name: str, units: pd.DataFrame, settings: ComparisonSettings) -> BindRate:
    edge = settings.review_above
    gap = units["gap"].where(units["enough_data"])
    cheaper, close, dearer = (
        float(units.loc[chosen, "accepted"].mean())
        if chosen.sum() >= settings.min_our_lines
        else None
        for chosen in (gap < -edge, gap.between(-edge, edge), gap > edge)
    )
    return BindRate(
        name=name,
        accepted=int(units["accepted"].sum()),
        total=len(units),
        rate=float(units["accepted"].mean()) if len(units) else None,
        by_country={
            country: float(group.mean()) for country, group in units.groupby("country")["accepted"]
        },
        cheaper=cheaper,
        close=close,
        dearer=dearer,
    )
