"""Which price against competitors gives close to the best profit, and how far a dear quote is
from it.

The yardstick is the competitor benchmark: what the competitor documents say others charge for the
same country, product and industry. It rests on a few hundred lines, so the documents are resampled
along with the clients. Our own usual premium only serves as a cross-check of the list.
"""

from collections.abc import Iterator

import numpy as np
import pandas as pd
from pydantic import BaseModel

from competesignal.analysis.benchmark import GROUP, add_benchmark, levels_and_factors
from competesignal.analysis.clients import Preference, preference, with_client
from competesignal.analysis.folds import client_folds
from competesignal.analysis.metrics import Metric, Metrics
from competesignal.config import ComparisonSettings, PricingSettings
from competesignal.tables.master import OPEN_STATUSES

PRICE_STEPS = [-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
_RESAMPLES = 1000


class PriceStep(BaseModel):
    """Lines within one range of price against competitors. Bound and lapsed lines only."""

    label: str
    lines: int
    level: float  # Typical premium of these lines, where 1 is the competitor benchmark
    bind_rate: float


class Move(BaseModel):
    """How far lines outside the good range are from it. A negative cut is a rise."""

    label: str
    open_lines: int  # Still valid
    least: float  # To the near edge of the good range
    suggested: float  # To the target
    most: float  # To the far edge of the good range
    bind_now: float
    bind_after: float  # At the target
    profit_change: list[float]  # At the target, for each assumption on other costs


class PriceTest(BaseModel):
    """What comes out of a part of the data, and how a target suits lines it was not made for."""

    name: str
    lines: int  # Bound and lapsed lines that the target is tried on
    target: float  # Worked out on this part of the data
    range_low: float
    range_high: float
    share_of_best: float  # Profit on those lines, against the best possible for them


class Pricing(BaseModel):
    claims_share: float  # Past claims as a share of premium
    commission_share: float
    other_costs: list[float]
    target: float  # Against the competitor benchmark, 0.05 is 5% dearer
    target_low: float  # 95% range when clients and competitor documents are resampled
    target_high: float
    share_of_best: float  # Profit at the target against the best possible, in the worst case
    near_best: float  # What counts as close to the best profit
    range_low: float  # Lowest and highest price with at least that profit, in the worst case
    range_high: float
    range_low_between: tuple[float, float]  # 95% range of each end
    range_high_between: tuple[float, float]
    folds: list[PriceTest]  # Without one group of clients, tried on that group
    countries: list[PriceTest]  # One country alone. The target for all is tried on it.
    steps: list[PriceStep]
    cuts: list[Move]  # Lines above the range
    rise: Move | None  # Lines below the range
    pairs: list[Preference]
    below_range: float  # Share of our lines
    above_range: float
    advice_lines: int
    advice_quotes: int
    advice_on_review: int  # Lines that are on the review list as well
    advice_above_usual: int  # Lines that are also above our own usual premium
    claims_first: int
    close_calls: int  # Lines that may be within the range, as its top end is not exact
    metrics: list[Metric]


def study_prices(
    ours: pd.DataFrame,
    competitors: pd.DataFrame,
    comparison: ComparisonSettings,
    pricing: PricingSettings,
) -> tuple[Pricing | None, pd.DataFrame]:
    """Return the figures, and a suggested premium for each valid open line that is too dear."""
    usable = with_client(competitors[competitors["price_is_comparable"].astype(bool)])
    ours = with_client(against_usual(ours))
    lines = against_competitors(ours, usable, comparison)
    decided = lines[lines["status"].isin(["Bound", "Lapsed"])]
    curve = _Curve(decided, comparison.min_our_lines)
    if len(curve.level) < 2:
        return None, lines.iloc[:0].reindex(columns=ADVICE_COLUMNS)

    costs = _Costs(
        claims=float(lines["loss_ratio_pct_prior"].mean() / 100),
        commission=float(lines["commission_pct"].mean() / 100),
        other=pricing.other_costs,
        typical=float(1 + lines["gap"].median()),
    )
    best = _best_range(curve.level, curve.rate, costs, pricing.near_best)
    again = [
        _best_range(curve.level, rate, costs, pricing.near_best)
        for rate in _resampled(curve, decided, usable, comparison)
    ]
    between = {
        name: np.quantile([getattr(result, name) for result in again], [0.025, 0.975]) - 1
        for name in ("target", "low", "high")
    }
    valid = pd.to_datetime(lines["quote_valid_until"]) >= pd.Timestamp(comparison.as_of)
    is_open = lines["status"].isin(OPEN_STATUSES)
    dear = lines[valid & is_open & (1 + lines["gap"] > best.high)]
    advice = _advice(dear, curve, costs, best, between["high"][1])
    edges = [best.high - 1]
    # A group narrower than this would hold very few lines.
    edges += [edge for edge in comparison.price_bands if edge > edges[0] + 0.02]
    moves = [
        _move(decided, advice, curve, costs, best, bounds, comparison.min_our_lines)
        for bounds in zip(edges, [*edges[1:], np.inf], strict=True)
    ]
    view = Pricing(
        claims_share=costs.claims,
        commission_share=costs.commission,
        other_costs=costs.other,
        target=best.target - 1,
        target_low=between["target"][0],
        target_high=between["target"][1],
        share_of_best=best.share,
        near_best=pricing.near_best,
        range_low=best.low - 1,
        range_high=best.high - 1,
        range_low_between=tuple(between["low"]),
        range_high_between=tuple(between["high"]),
        folds=_on_new_clients(ours, usable, comparison, costs, pricing.near_best),
        countries=_by_country(decided, comparison.min_our_lines, costs, pricing.near_best, best),
        steps=curve.steps(),
        cuts=[move for move in moves if move],
        rise=_move(
            decided, advice, curve, costs, best, (-1.0, best.low - 1), comparison.min_our_lines
        ),
        pairs=_same_client(decided, comparison.min_our_lines),
        below_range=float((1 + lines["gap"] < best.low).mean()),
        above_range=float((1 + lines["gap"] > best.high).mean()),
        advice_lines=len(advice),
        advice_quotes=advice["quote_id"].nunique(),
        advice_on_review=int((advice["gap"] > comparison.review_above).sum()),
        advice_above_usual=int((advice["net_premium"] > advice["usual_premium"]).sum()),
        claims_first=int(advice["check_claims_first"].sum()),
        close_calls=int(advice["close_call"].sum()),
        metrics=[],
    )
    view.metrics = _describe(view)
    return view, advice[ADVICE_COLUMNS].sort_values("gap", ascending=False)


def against_competitors(
    ours: pd.DataFrame, usable: pd.DataFrame, comparison: ComparisonSettings
) -> pd.DataFrame:
    """Our lines with a competitor benchmark, and the `gap` to it."""
    lines = add_benchmark(ours, usable, comparison)
    return lines[lines["enough_data"]]


def against_usual(ours: pd.DataFrame, enough: int = 1) -> pd.DataFrame:
    """Our lines with our own usual premium, the median for the same country, product and industry,
    and how far each line is `above` it.
    """
    alike = ours.groupby([*GROUP, "industry_label"])["net_premium"]
    lines = ours.assign(usual_premium=alike.transform("median"))
    lines["above"] = lines["net_premium"] / lines["usual_premium"] - 1
    return lines[alike.transform("size") >= enough]


def _on_new_clients(
    ours: pd.DataFrame,
    usable: pd.DataFrame,
    comparison: ComparisonSettings,
    costs: "_Costs",
    near_best: float,
) -> list[PriceTest]:
    """Work everything out again without one group of clients, their competitor documents included,
    and see how much of the best profit that target gives for the group left out.
    """
    folds = []
    enough = comparison.min_our_lines
    for number, left_out in enumerate(client_folds(ours["client"]), start=1):
        others = usable[~usable["client"].isin(ours.loc[left_out, "client"])]
        lines = against_competitors(ours.assign(new=left_out), others, comparison)
        decided = lines[lines["status"].isin(["Bound", "Lapsed"])]
        new = decided["new"]
        known, unseen = _Curve(decided[~new], enough), _Curve(decided[new], enough)
        if min(len(known.level), len(unseen.level)) < 2:
            continue
        best = _best_range(known.level, known.rate, costs, near_best)
        folds.append(_test(str(number), int(new.sum()), best, best.target, unseen, costs))
    return folds


def _by_country(
    decided: pd.DataFrame, enough: int, costs: "_Costs", near_best: float, overall: "_Best"
) -> list[PriceTest]:
    """Does one target suit every country? If one side records tax in another way than it says, the
    gap to competitors is off by the same share on every line of a country.
    """
    tests = []
    for country, lines in decided.groupby("country"):
        curve = _Curve(lines, enough)
        if len(curve.level) > 1:
            best = _best_range(curve.level, curve.rate, costs, near_best)
            tests.append(_test(country, len(lines), best, overall.target, curve, costs))
    return tests


def _test(
    name: str, lines: int, best: "_Best", tried: float, on: "_Curve", costs: "_Costs"
) -> PriceTest:
    return PriceTest(
        name=name,
        lines=lines,
        target=best.target - 1,
        range_low=best.low - 1,
        range_high=best.high - 1,
        share_of_best=np.interp(tried, *_shares(on.level, on.rate, costs)),
    )


class _Curve:
    """The share of decided lines that were accepted, at each price level."""

    def __init__(self, decided: pd.DataFrame, enough: int):
        edges = [-1.0, *PRICE_STEPS, np.inf]
        lines = decided.assign(
            step=_step(decided["gap"]),
            level=1 + decided["gap"],
            bound=decided["status"].eq("Bound"),
        )
        table = lines.groupby("step").agg(
            lines=("bound", "size"), level=("level", "median"), rate=("bound", "mean")
        )
        table = table[table["lines"] >= enough]
        self.step = table.index.to_numpy()
        self.labels = [_label(edges[i], edges[i + 1]) for i in self.step]
        self.lines = table["lines"].to_numpy()
        self.level = table["level"].to_numpy()
        self.rate = table["rate"].to_numpy()

    def __call__(self, level) -> np.ndarray:
        return np.interp(level, self.level, self.rate)

    def steps(self) -> list[PriceStep]:
        rows = zip(self.labels, self.lines, self.level, self.rate, strict=True)
        return [PriceStep(label=a, lines=b, level=c, bind_rate=d) for a, b, c, d in rows]


def _step(gap) -> np.ndarray:
    """The number of the price step. A gap on an edge belongs to the step below it."""
    return np.searchsorted(PRICE_STEPS, gap, side="left")


def _resampled(
    curve: _Curve, decided: pd.DataFrame, usable: pd.DataFrame, comparison: ComparisonSettings
) -> Iterator[np.ndarray]:
    """The rates as they could have come out with other clients and other competitor documents:
    draw as many of each as there are, whole clients and whole documents, again and again.
    """
    random = np.random.default_rng(0)
    premium = decided["net_premium"].to_numpy()
    bound = decided["status"].eq("Bound").to_numpy(float)
    client, clients = pd.factorize(decided["client"])
    cell = decided.groupby([*GROUP, "industry_label"]).ngroup().to_numpy()
    cells = decided.iloc[np.unique(cell, return_index=True)[1]]
    in_group = pd.MultiIndex.from_frame(cells[GROUP])
    document, documents = pd.factorize(usable["source_file"])
    rows = [np.flatnonzero(document == number) for number in range(len(documents))]
    steps = len(PRICE_STEPS) + 1
    for _ in range(_RESAMPLES):
        drawn = np.concatenate([rows[i] for i in random.integers(len(rows), size=len(rows))])
        levels, factors = levels_and_factors(usable.iloc[drawn].reset_index(drop=True), comparison)
        benchmark = (
            levels.reindex(in_group).to_numpy()
            * cells["industry_label"].map(factors).fillna(1).to_numpy()
        )
        # A country and product that was not drawn keeps its benchmark.
        benchmark = np.where(np.isnan(benchmark), cells["competitor_benchmark"], benchmark)
        step = _step(premium / benchmark[cell] - 1)
        picked = random.integers(len(clients), size=len(clients))
        weight = np.bincount(picked, minlength=len(clients))[client]
        lines = np.bincount(step, weight, steps)[curve.step]
        accepted = np.bincount(step, weight * bound, steps)[curve.step]
        yield np.where(lines > 0, accepted / np.maximum(lines, 1), curve.rate)


def _label(low: float, high: float) -> str:
    def pct(edge: float) -> str:
        return f"{abs(edge) * 100:.3g}%"

    def side(edge: float) -> str:
        return f"{pct(edge)} {'dearer' if edge > 0 else 'cheaper'}"

    if low == -1:
        return "cheaper" if high == 0 else f"{'less' if high > 0 else 'more'} than {side(high)}"
    if high == np.inf:
        return f"more than {side(low)}" if low else "dearer"
    if low < 0 < high:
        return f"{side(low)} to {side(high)}"
    return f"{pct(high)} to {side(low)}" if high <= 0 else f"{pct(low)} to {side(high)}"


class _Costs(BaseModel):
    """Costs as a share of premium. Commission follows the price of a quote. The others do not: they
    are taken at our typical premium. `typical` is that premium, where 1 is the benchmark.
    """

    claims: float
    commission: float
    other: list[float]
    typical: float

    def margin(self, level, other: float, claims=None):
        """What is left at a price. `claims` are those of one client, where 1 is the benchmark."""
        claims = self.claims * self.typical if claims is None else claims
        return level * (1 - self.commission) - claims - other * self.typical


class _Best(BaseModel):
    """Price levels, where 1 is the competitor benchmark."""

    target: float
    share: float  # Profit at the target against the best possible, in the worst case
    low: float
    high: float


def _shares(level: np.ndarray, rate: np.ndarray, costs: _Costs) -> tuple[np.ndarray, np.ndarray]:
    """For each price: the profit as a share of the best possible, in the worst cost case.

    Profit per quote is the chance that the client accepts, times what is left of the premium.
    """
    levels = np.arange(np.ceil(level[0] * 100), np.floor(level[-1] * 100) + 1) / 100
    chance = np.interp(levels, level, rate)
    profits = [chance * costs.margin(levels, other) for other in costs.other]
    if min(profit.max() for profit in profits) <= 0:
        raise ValueError("no price covers the costs. Lower other_costs in config.toml.")
    return levels, np.min([profit / profit.max() for profit in profits], axis=0)


def _best_range(level: np.ndarray, rate: np.ndarray, costs: _Costs, near_best: float) -> _Best:
    """The price that stays closest to the best profit whatever the other costs are, and the
    prices around it that come near enough.
    """
    levels, shares = _shares(level, rate, costs)
    best = low = high = int(shares.argmax())
    while low > 0 and shares[low - 1] >= near_best:
        low -= 1
    while high < len(levels) - 1 and shares[high + 1] >= near_best:
        high += 1
    return _Best(target=levels[best], share=shares[best], low=levels[low], high=levels[high])


ADVICE_COLUMNS = [
    "quote_id",
    "coverage_id",
    "insured_name",
    "country",
    "product_line",
    "industry_label",
    "assigned_sales_rep",
    "quote_valid_until",
    "currency",
    "net_premium",
    "competitor_benchmark",
    "competitor_lines",
    "gap",
    "least_cut",
    "suggested_cut",
    "suggested_premium",
    "usual_premium",
    "coverage_limit",
    "deductible",
    "claims_count_prior_3yrs",
    "loss_ratio_pct_prior",
    "check_claims_first",
    "close_call",
]


def _advice(
    dear: pd.DataFrame, curve: _Curve, costs: _Costs, best: _Best, highest_top: float
) -> pd.DataFrame:
    level = 1 + dear["gap"]
    # If this client's past claims repeat, is the cut still worth it? Uses the middle cost case.
    other = sorted(costs.other)[len(costs.other) // 2]
    claims = dear["loss_ratio_pct_prior"] / 100 * level
    now = curve(level) * costs.margin(level, other, claims)
    after = curve(best.target) * costs.margin(best.target, other, claims)
    return dear.assign(
        least_cut=1 - best.high / level,
        suggested_cut=1 - best.target / level,
        suggested_premium=(dear["competitor_benchmark"] * best.target).round(2),
        check_claims_first=(after <= now) | (costs.margin(best.target, other, claims) <= 0),
        close_call=dear["gap"] <= highest_top,
    )


def _move(
    decided: pd.DataFrame,
    advice: pd.DataFrame,
    curve: _Curve,
    costs: _Costs,
    best: _Best,
    bounds: tuple[float, float],
    enough: int,
) -> Move | None:
    low, high = bounds
    group = decided[(decided["gap"] > low) & (decided["gap"] <= high)]
    if len(group) < enough:
        return None
    level = 1 + group["gap"].to_numpy()
    near, far = (best.high, best.low) if low >= best.high - 1 else (best.low, best.high)
    now = [(curve(level) * costs.margin(level, other)).mean() for other in costs.other]
    after = [float(curve(best.target)) * costs.margin(best.target, other) for other in costs.other]
    return Move(
        label=_label(low, high),
        open_lines=int(((advice["gap"] > low) & (advice["gap"] <= high)).sum()),
        least=float(np.median(1 - near / level)),
        suggested=float(np.median(1 - best.target / level)),
        most=float(np.median(1 - far / level)),
        bind_now=float(curve(level).mean()),
        bind_after=float(curve(best.target)),
        profit_change=[b / a - 1 for a, b in zip(now, after, strict=True)],
    )


def _same_client(decided: pd.DataFrame, enough: int) -> list[Preference]:
    """Does the cheaper of two quotes to one client win, below and above the benchmark?"""
    lines = decided.assign(bound=decided["status"].eq("Bound"), lower_price=-decided["net_premium"])
    found = [
        preference(lines[chosen], name, "lower_price", enough)
        for name, chosen in (
            ("Both quotes at or below the competitor benchmark", lines["gap"] <= 0),
            ("Both quotes above the competitor benchmark", lines["gap"] > 0),
        )
    ]
    return [pair for pair in found if pair]


def than_competitors(gap: float) -> str:
    percent = round(gap * 100)
    if percent == 0:
        return "level with competitors"
    return f"{abs(percent)}% {'dearer' if percent > 0 else 'cheaper'} than competitors"


def _describe(view: Pricing) -> list[Metric]:
    metrics = Metrics()
    metrics.add(
        "price.target",
        "target price against competitors: close to the best profit for every assumption on other "
        "costs",
        view.target,
        than_competitors(view.target),
    )
    metrics.add(
        "price.target_low",
        "lower end of its 95% range",
        view.target_low,
        than_competitors(view.target_low),
    )
    metrics.add(
        "price.target_high",
        "upper end of its 95% range",
        view.target_high,
        than_competitors(view.target_high),
    )
    metrics.percent(
        "price.share_of_best",
        "profit per quote at the target, as a share of the best possible, in the worst case",
        view.share_of_best,
    )
    metrics.percent(
        "price.near_best",
        "share of the best profit that counts as good enough (set by a person)",
        view.near_best,
    )
    metrics.add(
        "price.range_low",
        "lowest price that is good enough for every assumption on other costs",
        view.range_low,
        than_competitors(view.range_low),
    )
    metrics.add(
        "price.range_high",
        "highest price that is good enough for every assumption on other costs",
        view.range_high,
        than_competitors(view.range_high),
    )
    for end, name, (least, most) in (
        ("range_low", "lowest", view.range_low_between),
        ("range_high", "highest", view.range_high_between),
    ):
        for side, value in (("lower", least), ("upper", most)):
            metrics.add(
                f"price.{end}_{side}",
                f"{side} end of the 95% range of that {name} price",
                value,
                than_competitors(value),
            )
    if view.folds:
        _describe_folds(metrics, view.folds)
    for test in view.countries:
        id = f"price.country.{test.name}"
        metrics.add(
            f"{id}.target",
            f"target price worked out on {test.name} alone",
            test.target,
            than_competitors(test.target),
        )
        metrics.percent(
            f"{id}.share",
            f"profit per quote in {test.name} at the target for all countries, as a share of the "
            "best possible there",
            test.share_of_best,
        )
    metrics.percent("price.below_range", "share of our lines below that range", view.below_range)
    metrics.percent("price.above_range", "share of our lines above that range", view.above_range)
    metrics.percent("price.claims", "past claims as a share of premium", view.claims_share)
    metrics.percent("price.commission", "commission as a share of premium", view.commission_share)
    metrics.percent("price.other_low", "other costs, lowest assumption", min(view.other_costs))
    metrics.percent("price.other_high", "other costs, highest assumption", max(view.other_costs))
    for number, step in enumerate(view.steps, start=1):
        metrics.add(f"price.step{number}.name", "name of this group", step.label, step.label)
        metrics.percent(
            f"price.step{number}.bind",
            f"bind rate of bound and lapsed lines priced {step.label} than competitors",
            step.bind_rate,
        )
    for number, cut in enumerate(view.cuts, start=1):
        _describe_move(metrics, f"price.cut{number}", cut, "cut", 1)
    if view.rise:
        _describe_move(metrics, "price.rise", view.rise, "rise", -1)
    for number, pair in enumerate(view.pairs, start=1):
        metrics.percent(
            f"price.pair{number}",
            f"same client and product, one quote accepted and one lapsed. {pair.name}: how often "
            f"the cheaper one was accepted (50% = price makes no difference; "
            f"{'clear' if pair.matters else 'no clear'} difference)",
            pair.share,
        )
    metrics.count(
        "price.advice_lines",
        "lines on the re-pricing list: open, valid and above the good range",
        view.advice_lines,
    )
    metrics.count("price.advice_quotes", "quotes that hold those lines", view.advice_quotes)
    metrics.count(
        "price.advice_clear",
        "of those lines, how many are clearly above the good range: dearer than the upper end of "
        "the 95% range of its highest price",
        view.advice_lines - view.close_calls,
    )
    metrics.count(
        "price.close_calls",
        "of those lines, all others: so little above the good range that they may be inside it",
        view.close_calls,
    )
    metrics.count(
        "price.advice_on_review",
        "of those lines, how many are on the review list as well",
        view.advice_on_review,
    )
    metrics.count(
        "price.advice_above_usual",
        "of those lines, how many are also above our own usual premium",
        view.advice_above_usual,
    )
    metrics.count(
        "price.claims_first",
        "of those lines, how many need a look at the client's past claims before any cut. They can "
        "be clearly above the range or close to it",
        view.claims_first,
    )
    return metrics.items


def _describe_folds(metrics: Metrics, folds: list[PriceTest]) -> None:
    tried = "worked out again without one group of clients at a time"
    metrics.count("price.fold_runs", f"how often the target was {tried}", len(folds))
    for side, pick in (("lowest", min), ("highest", max)):
        target = pick(fold.target for fold in folds)
        metrics.add(
            f"price.fold_target_{side}",
            f"{side} target when {tried}",
            target,
            than_competitors(target),
        )
        metrics.percent(
            f"price.fold_share_{side}",
            f"{side} profit per quote for the clients left out, at the target found without them, "
            "as a share of the best possible for them",
            pick(fold.share_of_best for fold in folds),
        )


def _describe_move(metrics: Metrics, id: str, move: Move, word: str, sign: int) -> None:
    where = f"lines {move.label} than competitors"
    metrics.add(f"{id}.name", "name of this group", move.label, move.label)
    if word == "cut":
        metrics.count(f"{id}.open", f"{where}: open and still valid", move.open_lines)
    for name, meaning, value in (
        ("least", "smallest {} that brings a typical line into the range", move.least),
        ("suggested", "{} that brings a typical line to the target", move.suggested),
        ("most", "{} that brings a typical line to the far end of the range", move.most),
    ):
        metrics.percent(f"{id}.{name}", f"{where}: {meaning.format(word)}", sign * value)
    metrics.percent(f"{id}.bind_now", f"{where}: bind rate at this price", move.bind_now)
    metrics.percent(f"{id}.bind_after", f"{where}: bind rate at the target", move.bind_after)
    for name, change in (("low", min(move.profit_change)), ("high", max(move.profit_change))):
        metrics.percent(
            f"{id}.profit_{name}",
            f"{where}: {name} estimate of the change in profit per quote at the target",
            change,
        )
