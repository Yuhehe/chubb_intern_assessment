"""Compare our premiums with competitors, by country and product line.

All figures come from this module. The LLM that writes the conclusions only refers to them by id.
Both sides are compared before tax: our `net_premium` with the competitors' `premium_net`,
adjusted for how competitors price the client's industry.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel

from competesignal.bind_rates import BindRate, bind_rates
from competesignal.config import ComparisonSettings
from competesignal.master import OPEN_STATUSES
from competesignal.metrics import Metric, Metrics, difference, slug

GROUP = ["country", "product_line"]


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


class BenchmarkTest(BaseModel):
    """Typical error of the benchmark on competitor premiums.

    Much better on seen than on unseen premiums would mean that it only fits this sample.
    """

    seen: float | None
    unseen: float | None  # Each document is left out in turn
    unseen_without_industry: float | None
    unseen_shuffled_industries: float | None


class Comparison(BaseModel):
    positions: list[Position]
    bands: list[Band]
    checks: list[Check]
    bind_rates: list[BindRate]
    industries: dict[str, float]
    benchmark: BenchmarkTest | None
    metrics: list[Metric]
    our_lines: int
    compared_lines: int
    competitor_lines: int
    comparable_competitor_lines: int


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
        bind_rates=bind_rates(lines, settings),
        industries=_levels_and_factors(usable, settings)[1].to_dict(),
        benchmark=_test_benchmark(usable, settings) if len(compared) else None,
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

    The benchmark is the competitors' level for the same country and product, times a factor for
    the client's industry. There are too few competitor lines for a median per industry as well.
    """
    levels, factors = _levels_and_factors(usable, settings, group)
    segments = usable.groupby(group, as_index=False).agg(
        competitor_lines=("premium_net", "size"), competitor_median=("premium_net", "median")
    )
    segments["enough_data"] = segments["competitor_lines"] >= settings.min_competitor_lines
    segments = segments.merge(levels.rename("competitor_level").reset_index(), on=group)
    lines = ours.merge(segments, on=group, how="left", validate="many_to_one")
    lines["enough_data"] = lines["enough_data"].eq(True)
    lines["competitor_benchmark"] = lines["competitor_level"] * _factor(lines, factors)
    lines["gap"] = lines["net_premium"] / lines["competitor_benchmark"] - 1
    lines["bound"] = lines["status"].eq("Bound")
    lines["open"] = lines["status"].isin(OPEN_STATUSES)
    return lines


_SETTLED = 0.001  # Stop when no factor moves by more than about 0.1%
_MAX_ROUNDS = 10


def _levels_and_factors(
    usable: pd.DataFrame, settings: ComparisonSettings, group=GROUP
) -> tuple[pd.Series, pd.Series]:
    """Split competitor premiums into a level per country and product and a factor per industry.

    A plain median moves with the industries that happen to be in a few documents. So each premium
    is divided by its industry's factor before the median is taken. Levels and factors depend on
    each other and are worked out in turn until they settle (median polish).
    """
    keys = [usable[column] for column in group]
    premium = usable["premium_net"]
    enough = premium.groupby(keys).transform("size") >= settings.min_competitor_lines
    counts = usable.loc[enough, "industry_label"].value_counts()
    # An industry with too few lines keeps the factor 1.
    factors = pd.Series(1.0, index=sorted(counts.index[counts >= settings.min_industry_lines]))
    for _ in range(_MAX_ROUNDS if len(factors) else 0):
        adjusted = premium / _factor(usable, factors)
        relative = (premium / adjusted.groupby(keys).transform("median"))[enough]
        updated = relative.groupby(usable["industry_label"]).median()[factors.index]
        updated /= np.exp(np.log(updated).mean())  # The factors are around 1 on average.
        change = np.log(updated / factors).abs().max()
        factors = updated
        if change < _SETTLED:
            break
    return (premium / _factor(usable, factors)).groupby(keys).median(), factors


def _factor(lines: pd.DataFrame, factors: pd.Series) -> pd.Series:
    return lines["industry_label"].map(factors).fillna(1.0)


def _test_benchmark(usable: pd.DataFrame, settings: ComparisonSettings) -> BenchmarkTest:
    """How far the benchmark is from competitor premiums, seen and unseen (median, in %)."""
    seen = _add_benchmark(_as_ours(usable), usable, settings)
    # Give each document the industry of another one. If the factors only fitted chance, the
    # benchmark would predict these premiums as well as the real ones.
    industries = usable.drop_duplicates("source_file").set_index("source_file")["industry_label"]
    order = np.random.default_rng(0).permutation(len(industries))
    mixed_up = dict(zip(industries.index, industries.iloc[order], strict=True))
    shuffled = usable.assign(industry_label=usable["source_file"].map(mixed_up))
    no_industry = settings.model_copy(update={"min_industry_lines": len(usable) + 1})
    return BenchmarkTest(
        seen=_typical_error(seen),
        unseen=_unseen_error(usable, settings),
        unseen_without_industry=_unseen_error(usable, no_industry),
        unseen_shuffled_industries=_unseen_error(shuffled, settings),
    )


def _unseen_error(usable: pd.DataFrame, settings: ComparisonSettings) -> float | None:
    """Leave out each document in turn and predict its premiums from all the others."""
    return _typical_error(
        pd.concat(
            _add_benchmark(_as_ours(held_out), usable.drop(held_out.index), settings)
            for _, held_out in usable.groupby("source_file")
        )
    )


def _as_ours(usable: pd.DataFrame) -> pd.DataFrame:
    lines = usable[[*GROUP, "industry_label"]]
    return lines.assign(net_premium=usable["premium_net"], status="")


def _typical_error(predicted: pd.DataFrame) -> float | None:
    errors = predicted.loc[predicted["enough_data"], "gap"].abs()
    return float(errors.median()) if len(errors) else None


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
    metrics = Metrics()
    metrics.count("our_lines", "our coverage lines", len(lines))
    metrics.count("compared_lines", "our lines with a competitor benchmark", len(compared))
    metrics.percent("bind_all", "our bind rate, all lines", float(lines["bound"].mean()))
    for view in comparison.bind_rates[1:]:
        metrics.percent(f"bind.{slug(view.name)}", f"another way to count: {view.name}", view.rate)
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
        comparison.benchmark.unseen if comparison.benchmark else None,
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
            f"industry.{slug(industry)}.factor",
            f"{industry}: how competitors price it against the average industry",
            factor - 1,
            difference(factor - 1),
        )

    for position in comparison.positions:
        if not position.enough_data:
            continue
        id = f"position.{position.country}.{slug(position.product_line)}"
        name = f"{position.country} {position.product_line}"
        metrics.add(
            f"{id}.gap",
            f"{name}: our typical price against competitors, allowing for industry",
            position.gap,
            difference(position.gap),
        )
        metrics.money(
            f"{id}.ours", f"{name}: our median premium", position.our_median, position.currency
        )
        metrics.money(
            f"{id}.theirs",
            f"{name}: competitor median premium, before allowing for industry",
            position.competitor_median,
            position.currency,
        )
        metrics.count(f"{id}.n", f"{name}: competitor lines", position.competitor_lines)
        metrics.percent(f"{id}.bind", f"{name}: our bind rate", position.bind_rate)

    scopes = [("all", "all compared lines", compared)]
    for column in ("product_line", "country", "sme_size_band", "industry_label", "channel"):
        scopes += [(slug(name), name, group) for name, group in compared.groupby(column)]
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
