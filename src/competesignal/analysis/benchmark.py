"""What competitors would charge for each of our lines: the price benchmark.

Both sides are compared before tax: our `net_premium` with the competitors' `premium_net`,
adjusted for how competitors price the client's industry.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from pydantic import BaseModel

from competesignal.config import ComparisonSettings
from competesignal.tables.master import OPEN_STATUSES

GROUP = ["country", "product_line"]


class BenchmarkTest(BaseModel):
    """Typical error of the benchmark on competitor premiums.

    Much better on seen than on unseen premiums would mean that it only fits this sample.
    """

    seen: float | None
    unseen: float | None  # Each document is left out in turn
    unseen_without_industry: float | None
    unseen_shuffled_industries: float | None  # Typical, over all shuffles
    shuffles: int
    shuffles_as_good: int  # Shuffles that did as well as the real industries

    @property
    def industry_helps(self) -> bool:
        """Is the industry factor better than none, and better than chance would make it?"""
        if self.unseen is None or self.unseen_without_industry is None:
            return False
        return (
            self.unseen < self.unseen_without_industry
            and self.shuffles_as_good < 0.05 * self.shuffles
        )

    @property
    def verdict(self) -> str:
        if self.industry_helps:
            return "So the industry factor makes the benchmark better, and not by chance."
        return "So there is no clear sign that the industry factor makes the benchmark better."


def add_benchmark(
    ours: pd.DataFrame, usable: pd.DataFrame, settings: ComparisonSettings, group=GROUP
) -> pd.DataFrame:
    """Add what competitors would charge for each of our lines.

    The benchmark is the competitors' level for the same country and product, times a factor for
    the client's industry. There are too few competitor lines for a median per industry as well.
    """
    levels, factors = levels_and_factors(usable, settings, group)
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
_SHUFFLES = 40
_PARTS = 10  # For the shuffles, a tenth of the documents is left out at a time. It is faster.


def levels_and_factors(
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


def check_benchmark(usable: pd.DataFrame, settings: ComparisonSettings) -> BenchmarkTest:
    """How far the benchmark is from competitor premiums, seen and unseen (median, in %)."""
    seen = add_benchmark(_as_ours(usable), usable, settings)
    no_industry = settings.model_copy(update={"min_industry_lines": len(usable) + 1})
    real = _unseen_error(usable, settings, _PARTS)
    shuffled = [
        error
        for error in (_unseen_error(mixed, settings, _PARTS) for mixed in _shuffled(usable))
        if error is not None
    ]
    return BenchmarkTest(
        seen=_typical_error(seen),
        unseen=_unseen_error(usable, settings),
        unseen_without_industry=_unseen_error(usable, no_industry),
        unseen_shuffled_industries=float(np.median(shuffled)) if shuffled else None,
        shuffles=len(shuffled),
        shuffles_as_good=sum(error <= real for error in shuffled) if real is not None else 0,
    )


def _shuffled(usable: pd.DataFrame) -> Iterator[pd.DataFrame]:
    """Give each document the industry of another one. If the factors only fitted chance, the
    benchmark would predict these premiums as well as the real ones.
    """
    industries = usable.drop_duplicates("source_file").set_index("source_file")["industry_label"]
    random = np.random.default_rng(0)
    for _ in range(_SHUFFLES):
        mixed_up = dict(zip(industries.index, random.permutation(industries), strict=True))
        yield usable.assign(industry_label=usable["source_file"].map(mixed_up))


def _unseen_error(
    usable: pd.DataFrame, settings: ComparisonSettings, parts: int | None = None
) -> float | None:
    """Leave out some documents in turn and predict their premiums from all the others. One
    document at a time, unless `parts` says into how many parts to split them.
    """
    documents = np.random.default_rng(0).permutation(usable["source_file"].unique())
    held_out = [
        usable["source_file"].isin(part)
        for part in np.array_split(documents, min(parts or len(documents), len(documents)))
    ]
    return _typical_error(
        pd.concat(
            add_benchmark(_as_ours(usable[chosen]), usable[~chosen], settings)
            for chosen in held_out
        )
    )


def _as_ours(usable: pd.DataFrame) -> pd.DataFrame:
    lines = usable[[*GROUP, "industry_label"]]
    return lines.assign(net_premium=usable["premium_net"], status="")


def _typical_error(predicted: pd.DataFrame) -> float | None:
    errors = predicted.loc[predicted["enough_data"], "gap"].abs()
    return float(errors.median()) if len(errors) else None
