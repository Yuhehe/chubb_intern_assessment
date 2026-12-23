"""Compare our premiums with competitors, by country and product line.

All figures come from this module. The LLM that writes the conclusions only refers to them by id.
Both sides are compared before tax: our `net_premium` with the competitors' `premium_net`,
adjusted for how competitors price the client's industry.
"""

from dataclasses import dataclass, field

import pandas as pd
from pydantic import BaseModel

from competesignal.config import ComparisonSettings
from competesignal.master import OPEN_STATUSES

GROUP = ["country", "product_line"]


class Metric(BaseModel):
    id: str
    description: str
    value: float | str
    text: str  # The value as shown to a reader


class Position(BaseModel):
    """Our price against the competitors' for one country and product line."""

    country: str
    product_line: str
    currency: str
    competitor_lines: int
    enough_data: bool
    our_lines: int
    our_median: float
    competitor_median: float | None
    competitor_low: float | None  # Lower and upper quartile
    competitor_high: float | None
    gap: float | None  # Median difference, allowing for the industry
    bind_rate: float


class Band(BaseModel):
    """Our lines within one range of price difference."""

    label: str
    lines: int
    open: int
    bind_rate: float | None
    bind_rate_closed: float | None


class Check(BaseModel):
    """Our bind rate when we are cheaper, close or dearer, for one view of the data."""

    name: str
    lines: int
    cheaper: float | None
    close: float | None
    dearer: float | None

    @property
    def holds(self) -> bool | None:
        if self.cheaper is None or self.dearer is None:
            return None
        return self.dearer < self.cheaper


class Comparison(BaseModel):
    positions: list[Position]
    bands: list[Band]
    checks: list[Check]
    industries: dict[str, float]
    benchmark_error: float | None
    metrics: list[Metric]
    our_lines: int
    compared_lines: int
    competitor_lines: int
    comparable_competitor_lines: int


@dataclass
class _Metrics:
    items: list[Metric] = field(default_factory=list)

    def add(self, id: str, description: str, value: float | str | None, text: str) -> None:
        if value is not None:
            self.items.append(Metric(id=id, description=description, value=value, text=text))

    def count(self, id: str, description: str, value: int) -> None:
        self.add(id, description, int(value), f"{int(value):,}")

    def percent(self, id: str, description: str, value: float | None) -> None:
        self.add(id, description, value, "" if value is None else f"{value:.1%}")

    def money(self, id: str, description: str, value: float, currency: str) -> None:
        self.add(id, description, value, f"{currency} {value:,.0f}")


def band_labels(edges: list[float]) -> list[str]:
    """Readable names for the ranges between the edges."""

    def pct(edge: float) -> str:
        return f"{abs(edge) * 100:g}%"

    def name(low: float, high: float) -> str:
        if low == -high:
            return f"within {pct(high)} of competitors"
        if high <= 0:
            return f"{pct(high)} to {pct(low)} cheaper"
        if low >= 0:
            return f"{pct(low)} to {pct(high)} dearer"
        return f"{pct(low)} cheaper to {pct(high)} dearer"

    def tail(edge: float) -> str:
        return f"{pct(edge)} {'cheaper' if edge < 0 else 'dearer'}"

    middle = [name(low, high) for low, high in zip(edges, edges[1:], strict=False)]
    return [f"more than {tail(edges[0])}", *middle, f"more than {tail(edges[-1])}"]


def compare(
    ours: pd.DataFrame, competitors: pd.DataFrame, settings: ComparisonSettings
) -> tuple[Comparison, pd.DataFrame]:
    """Return the figures, and our open quotes that are dearer than the benchmark."""
    competitors = competitors.rename(columns={"limit": "coverage_limit"})
    usable = competitors[competitors["price_is_comparable"].astype(bool)]
    lines = _add_benchmark(ours, usable, settings)
    labels = band_labels(settings.price_bands)
    valid_until = pd.to_datetime(lines["quote_valid_until"])
    lines["still_valid"] = valid_until >= pd.Timestamp(settings.as_of)
    compared = lines[lines["enough_data"]].copy()
    compared["band"] = pd.cut(
        compared["gap"], [-1.0, *settings.price_bands, float("inf")], labels=labels
    )

    positions = _positions(lines, usable)
    checks = _checks(ours, usable, compared, settings)
    comparison = Comparison(
        positions=positions,
        bands=_bands(compared, labels, settings.min_our_lines),
        checks=checks,
        industries=_industry_factors(usable, settings),
        benchmark_error=_benchmark_error(usable, settings) if len(compared) else None,
        metrics=[],
        our_lines=len(lines),
        compared_lines=len(compared),
        competitor_lines=len(competitors),
        comparable_competitor_lines=len(usable),
    )
    comparison.metrics = _describe(lines, compared, comparison, labels, settings)
    review = compared[compared["open"] & (compared["gap"] > settings.review_above)]
    order = ["still_valid", "gap", "net_premium"]
    return comparison, review.sort_values(order, ascending=False)


def _add_benchmark(
    ours: pd.DataFrame, usable: pd.DataFrame, settings: ComparisonSettings, group=GROUP
) -> pd.DataFrame:
    """Add what competitors would charge for each of our lines.

    The benchmark is the competitor median for the same country and product, times a factor for
    the client's industry. There are too few competitor lines for a median per industry as well.
    """
    medians = usable.groupby(group, as_index=False).agg(
        competitor_lines=("premium_net", "size"), competitor_median=("premium_net", "median")
    )
    medians["enough_data"] = medians["competitor_lines"] >= settings.min_competitor_lines
    lines = ours.merge(medians, on=group, how="left", validate="many_to_one")
    lines["enough_data"] = lines["enough_data"].eq(True)
    factors = lines["industry_label"].map(_industry_factors(usable, settings, group))
    lines["competitor_benchmark"] = lines["competitor_median"] * factors.fillna(1.0)
    lines["gap"] = lines["net_premium"] / lines["competitor_benchmark"] - 1
    lines["bound"] = lines["status"].eq("Bound")
    lines["open"] = lines["status"].isin(OPEN_STATUSES)
    return lines


def _industry_factors(
    usable: pd.DataFrame, settings: ComparisonSettings, group=GROUP
) -> dict[str, float]:
    """How competitors price each industry against their median for the country and product."""
    segments = usable.groupby(group)["premium_net"]
    enough = segments.transform("size") >= settings.min_competitor_lines
    relative = (usable["premium_net"] / segments.transform("median"))[enough]
    by_industry = relative.groupby(usable["industry_label"])
    counts = by_industry.size()
    return by_industry.median()[counts >= settings.min_industry_lines].to_dict()


def _benchmark_error(usable: pd.DataFrame, settings: ComparisonSettings) -> float | None:
    """How far the benchmark is from a competitor premium it has not seen (median, in %).

    Each document is left out in turn and its premiums are predicted from all the others.
    """
    errors = []
    for _, held_out in usable.groupby("source_file"):
        rest = usable.drop(held_out.index)
        predicted = _add_benchmark(
            held_out[[*GROUP, "industry_label"]].assign(
                net_premium=held_out["premium_net"], status=""
            ),
            rest,
            settings,
        )
        errors.append(predicted.loc[predicted["enough_data"], "gap"].abs())
    every = pd.concat(errors)
    return float(every.median()) if len(every) else None


def _checks(
    ours: pd.DataFrame, usable: pd.DataFrame, compared: pd.DataFrame, settings: ComparisonSettings
) -> list[Check]:
    """Does the pattern between price and bind rate survive other ways of looking at it?"""
    # Tax only matters in a country where our own quotes carry it.
    taxed = ours.groupby("country")["tax_amount"].sum().loc[lambda tax: tax > 0].index
    unclear_tax = usable["country"].isin(taxed) & usable["tax_basis"].eq("not_stated")
    views = [
        ("All compared lines", compared),
        ("Bound and lapsed lines only", compared[~compared["open"]]),
        (
            "Competitor premiums with a clear tax basis only",
            _add_benchmark(ours, usable[~unclear_tax], settings),
        ),
        (
            "Same limit as the competitor",
            _add_benchmark(ours, usable, settings, [*GROUP, "coverage_limit"]),
        ),
    ]
    for column, title in (
        ("country", "Country"),
        ("product_line", "Product"),
        ("sme_size_band", "Client size"),
        ("channel", "Channel"),
        ("industry_label", "Industry"),
    ):
        views += [(f"{title}: {name}", group) for name, group in compared.groupby(column)]

    checks = []
    for name, lines in views:
        lines = lines[lines["enough_data"]]
        edge = settings.review_above
        parts = (
            lines[lines["gap"] < -edge],
            lines[lines["gap"].between(-edge, edge)],
            lines[lines["gap"] > edge],
        )
        cheaper, close, dearer = (
            float(part["bound"].mean()) if len(part) >= settings.min_our_lines else None
            for part in parts
        )
        checks.append(
            Check(name=name, lines=len(lines), cheaper=cheaper, close=close, dearer=dearer)
        )
    return checks


def _positions(lines: pd.DataFrame, usable: pd.DataFrame) -> list[Position]:
    quartiles = usable.groupby(GROUP)["premium_net"].quantile([0.25, 0.75]).unstack()
    positions = []
    for (country, product), group in lines.groupby(GROUP):
        first = group.iloc[0]
        enough = bool(first["enough_data"])
        count = first["competitor_lines"]
        low, high = quartiles.loc[(country, product)] if enough else (None, None)
        positions.append(
            Position(
                country=country,
                product_line=product,
                currency=first["currency"],
                competitor_lines=0 if pd.isna(count) else int(count),
                enough_data=enough,
                our_lines=len(group),
                our_median=float(group["net_premium"].median()),
                competitor_median=float(first["competitor_median"]) if enough else None,
                competitor_low=low,
                competitor_high=high,
                gap=float(group["gap"].median()) if enough else None,
                bind_rate=float(group["bound"].mean()),
            )
        )
    return positions


def _bands(compared: pd.DataFrame, labels: list[str], min_lines: int) -> list[Band]:
    bands = []
    for label in labels:
        group = compared[compared["band"] == label]
        closed = group[~group["open"]]
        bands.append(
            Band(
                label=label,
                lines=len(group),
                open=int(group["open"].sum()),
                bind_rate=float(group["bound"].mean()) if len(group) >= min_lines else None,
                bind_rate_closed=(
                    float(closed["bound"].mean()) if len(closed) >= min_lines else None
                ),
            )
        )
    return bands


def _describe(
    lines: pd.DataFrame,
    compared: pd.DataFrame,
    comparison: Comparison,
    labels: list[str],
    settings: ComparisonSettings,
) -> list[Metric]:
    """Every figure that a conclusion may refer to."""
    metrics = _Metrics()
    metrics.count("our_lines", "our coverage lines", len(lines))
    metrics.count("compared_lines", "our lines with a competitor benchmark", len(compared))
    metrics.percent("bind_all", "our bind rate, all lines", float(lines["bound"].mean()))
    for number, label in enumerate(labels, start=1):
        metrics.add(f"band{number}", f"name of price band {number}", label, label)

    dear = compared["gap"] > settings.review_above
    threshold = f"{settings.review_above * 100:g}%"
    metrics.add("review_above", "threshold of the review list", settings.review_above, threshold)
    if len(compared):
        metrics.percent("dear_share", "share of our lines above that threshold", float(dear.mean()))
    review = compared[dear & compared["open"]]
    valid = review["still_valid"]
    metrics.count("review_lines", "open lines on the review list", len(review))
    metrics.count("review_quotes", "quotes that hold those lines", review["quote_id"].nunique())
    metrics.count("review_valid", "of those, lines the client can still accept", valid.sum())
    metrics.count("review_expired", "of those, lines past their validity date", (~valid).sum())
    for (country, currency), group in review.groupby(["country", "currency"]):
        name = f"in {country} on the review list"
        metrics.count(f"review.{country}.lines", f"open lines {name}", len(group))
        total = float(group["net_premium"].sum())
        metrics.money(f"review.{country}.premium", f"premium of lines {name}", total, currency)
        current = group[group["still_valid"]]
        metrics.count(f"review.{country}.valid", f"still valid lines {name}", len(current))
        total = float(current["net_premium"].sum())
        metrics.money(
            f"review.{country}.valid_premium",
            f"premium of still valid lines {name}",
            total,
            currency,
        )

    metrics.percent(
        "benchmark_error",
        "typical error of the benchmark on competitor premiums it has not seen",
        comparison.benchmark_error,
    )
    tested = [check for check in comparison.checks if check.holds is not None]
    metrics.count("checks", "ways of looking at the data that were tested", len(tested))
    metrics.count(
        "checks_held",
        "of those, how many show a lower bind rate when we are dearer than when we are cheaper",
        sum(check.holds for check in tested),
    )
    for industry, factor in comparison.industries.items():
        metrics.add(
            f"industry.{_slug(industry)}.factor",
            f"{industry}: how competitors price it against their median",
            factor - 1,
            _difference(factor - 1),
        )

    for position in comparison.positions:
        if not position.enough_data:
            continue
        id = f"position.{position.country}.{_slug(position.product_line)}"
        name = f"{position.country} {position.product_line}"
        metrics.add(
            f"{id}.gap",
            f"{name}: our typical price against competitors, allowing for industry",
            position.gap,
            _difference(position.gap),
        )
        metrics.money(
            f"{id}.ours", f"{name}: our median premium", position.our_median, position.currency
        )
        metrics.money(
            f"{id}.theirs",
            f"{name}: competitor median premium",
            position.competitor_median,
            position.currency,
        )
        metrics.count(f"{id}.n", f"{name}: competitor lines", position.competitor_lines)
        metrics.percent(f"{id}.bind", f"{name}: our bind rate", position.bind_rate)

    scopes = [("all", "all compared lines", compared)]
    for column in ("product_line", "country", "sme_size_band", "industry_label", "channel"):
        scopes += [(_slug(name), name, group) for name, group in compared.groupby(column)]
    for scope, name, group in scopes:
        for number, band in enumerate(_bands(group, labels, settings.min_our_lines), start=1):
            id, where = f"{scope}.band{number}", f"{name}, {band.label}"
            metrics.count(f"{id}.lines", f"{where}: lines", band.lines)
            metrics.count(f"{id}.open", f"{where}: open lines", band.open)
            metrics.percent(f"{id}.bind", f"{where}: bind rate", band.bind_rate)
            if scope == "all":
                metrics.percent(
                    f"{id}.bind_closed",
                    f"{where}: bind rate of bound and lapsed lines only",
                    band.bind_rate_closed,
                )
    return metrics.items


def _difference(gap: float) -> str:
    return f"{abs(gap):.1%} {'dearer' if gap > 0 else 'cheaper'}"


def _slug(name: str) -> str:
    return "_".join("".join(c if c.isalnum() else " " for c in name.lower()).split())
