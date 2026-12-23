"""Compare our premiums with competitors, by country and product line.

All figures come from this module. The LLM that writes the conclusions only refers to them by id.
Both sides are compared before tax: our `net_premium` with the competitors' `premium_net`.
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
    gap: float | None
    bind_rate: float


class Band(BaseModel):
    """Our lines within one range of price difference."""

    label: str
    lines: int
    open: int
    bind_rate: float | None
    bind_rate_closed: float | None


class Comparison(BaseModel):
    positions: list[Position]
    bands: list[Band]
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
    usable = competitors[competitors["price_is_comparable"].astype(bool)]
    benchmark = usable.groupby(GROUP, as_index=False).agg(
        competitor_lines=("premium_net", "size"), competitor_median=("premium_net", "median")
    )
    benchmark["enough_data"] = benchmark["competitor_lines"] >= settings.min_competitor_lines

    lines = ours.merge(benchmark, on=GROUP, how="left", validate="many_to_one")
    lines["enough_data"] = lines["enough_data"].eq(True)
    lines["bound"] = lines["status"].eq("Bound")
    lines["open"] = lines["status"].isin(OPEN_STATUSES)
    lines["gap"] = lines["net_premium"] / lines["competitor_median"] - 1
    labels = band_labels(settings.price_bands)
    compared = lines[lines["enough_data"]].copy()
    compared["band"] = pd.cut(
        compared["gap"], [-1.0, *settings.price_bands, float("inf")], labels=labels
    )

    positions = _positions(lines)
    bands = _bands(compared, labels, settings.min_our_lines)
    comparison = Comparison(
        positions=positions,
        bands=bands,
        metrics=_describe(lines, compared, positions, labels, settings),
        our_lines=len(lines),
        compared_lines=len(compared),
        competitor_lines=len(competitors),
        comparable_competitor_lines=len(usable),
    )
    review = compared[compared["open"] & (compared["gap"] > settings.review_above)]
    return comparison, review.sort_values(["gap", "net_premium"], ascending=False)


def _positions(lines: pd.DataFrame) -> list[Position]:
    positions = []
    for (country, product), group in lines.groupby(GROUP):
        first = group.iloc[0]
        enough = bool(first["enough_data"])
        ours = float(group["net_premium"].median())
        theirs = float(first["competitor_median"]) if enough else None
        count = first["competitor_lines"]
        positions.append(
            Position(
                country=country,
                product_line=product,
                currency=first["currency"],
                competitor_lines=0 if pd.isna(count) else int(count),
                enough_data=enough,
                our_lines=len(group),
                our_median=ours,
                competitor_median=theirs,
                gap=ours / theirs - 1 if enough else None,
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
    positions: list[Position],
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
    metrics.count("review_lines", "open lines on the review list", (dear & compared["open"]).sum())
    for (country, currency), group in compared[dear & compared["open"]].groupby(
        ["country", "currency"]
    ):
        name = f"in {country} on the review list"
        metrics.count(f"review.{country}.lines", f"open lines {name}", len(group))
        total = float(group["net_premium"].sum())
        metrics.money(f"review.{country}.premium", f"premium of lines {name}", total, currency)

    for position in positions:
        if not position.enough_data:
            continue
        id = f"position.{position.country}.{_slug(position.product_line)}"
        name = f"{position.country} {position.product_line}"
        side = "dearer" if position.gap > 0 else "cheaper"
        metrics.add(
            f"{id}.gap",
            f"{name}: our median against the competitor median",
            position.gap,
            f"{abs(position.gap):.1%} {side}",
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
    for column in ("product_line", "country", "sme_size_band"):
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


def _slug(name: str) -> str:
    return "_".join("".join(c if c.isalnum() else " " for c in name.lower()).split())
