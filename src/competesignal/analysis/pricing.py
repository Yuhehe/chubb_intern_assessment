"""Which price range gives close to the best profit, and how far a dear quote is from it.

The yardstick is our usual premium, the median of our own quotes for the same country, product and
industry. It rests on all of our lines, not on a few hundred competitor lines, and does not depend
on how each side records tax.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel

from competesignal.analysis.benchmark import GROUP
from competesignal.analysis.clients import Preference, preference, with_client
from competesignal.analysis.folds import client_folds
from competesignal.analysis.metrics import Metric, Metrics
from competesignal.config import ComparisonSettings, PricingSettings
from competesignal.tables.master import OPEN_STATUSES

PRICE_STEPS = [-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
_RESAMPLES = 1000


class PriceStep(BaseModel):
    """Lines within one range of price against our usual premium. Bound and lapsed lines only."""

    label: str
    lines: int
    level: float  # Typical premium of these lines, where 1 is the usual premium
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


class PriceFold(BaseModel):
    """What comes out without one group of clients, tried on that group."""

    lines: int  # Bound and lapsed lines of the clients left out
    target: float
    range_low: float
    range_high: float
    share_of_best: float  # Profit at this target for the clients left out, against their best


class Pricing(BaseModel):
    claims_share: float  # Past claims as a share of premium
    commission_share: float
    other_costs: list[float]
    target: float  # Against the usual premium, 0.05 is 5% above
    target_low: float  # 95% range when the clients are resampled
    target_high: float
    share_of_best: float  # Profit at the target against the best possible, in the worst case
    near_best: float  # What counts as close to the best profit
    range_low: float  # Lowest and highest price with at least that profit, in the worst case
    range_high: float
    range_low_between: tuple[float, float]  # 95% range of each end
    range_high_between: tuple[float, float]
    folds: list[PriceFold]
    steps: list[PriceStep]
    cuts: list[Move]  # Lines above the range
    rise: Move | None  # Lines below the range
    pairs: list[Preference]
    below_range: float  # Share of our lines
    above_range: float
    advice_lines: int
    advice_quotes: int
    claims_first: int
    close_calls: int  # Lines that may be within the range, as its top end is not exact
    metrics: list[Metric]


def study_prices(
    ours: pd.DataFrame, comparison: ComparisonSettings, pricing: PricingSettings
) -> tuple[Pricing | None, pd.DataFrame]:
    """Return the figures, and a suggested premium for each valid open line that is too dear."""
    ours = with_client(ours)
    lines = against_usual(ours, comparison.min_our_lines)
    decided = lines[lines["status"].isin(["Bound", "Lapsed"])]
    curve = _Curve(decided, comparison.min_our_lines)
    valid = pd.to_datetime(lines["quote_valid_until"]) >= pd.Timestamp(comparison.as_of)
    is_open = lines["status"].isin(OPEN_STATUSES)
    if len(curve.level) < 2:
        return None, lines.iloc[:0].reindex(columns=ADVICE_COLUMNS)

    costs = _Costs(
        claims=float(lines["loss_ratio_pct_prior"].mean() / 100),
        commission=float(lines["commission_pct"].mean() / 100),
        other=pricing.other_costs,
    )
    best = _best_range(curve.level, curve.rate, costs, pricing.near_best)
    again = [_best_range(curve.level, rate, costs, pricing.near_best) for rate in curve.resampled()]
    between = {
        name: np.quantile([getattr(result, name) for result in again], [0.025, 0.975]) - 1
        for name in ("target", "low", "high")
    }
    dear = lines[valid & is_open & (1 + lines["above"] > best.high)]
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
        folds=_on_new_clients(ours, comparison.min_our_lines, costs, pricing.near_best),
        steps=curve.steps(),
        cuts=[move for move in moves if move],
        rise=_move(
            decided, advice, curve, costs, best, (-1.0, best.low - 1), comparison.min_our_lines
        ),
        pairs=_same_client(decided, comparison.min_our_lines),
        below_range=float((1 + lines["above"] < best.low).mean()),
        above_range=float((1 + lines["above"] > best.high).mean()),
        advice_lines=len(advice),
        advice_quotes=advice["quote_id"].nunique(),
        claims_first=int(advice["check_claims_first"].sum()),
        close_calls=int(advice["close_call"].sum()),
        metrics=[],
    )
    view.metrics = _describe(view)
    return view, advice[ADVICE_COLUMNS].sort_values("above", ascending=False)


def against_usual(
    ours: pd.DataFrame, enough: int, learn_from: np.ndarray | None = None
) -> pd.DataFrame:
    """`learn_from` marks the lines that the usual premium is worked out on. All, if not given."""
    premium = ours["net_premium"]
    if learn_from is not None:
        premium = premium.where(learn_from)
    alike = premium.groupby([ours[name] for name in (*GROUP, "industry_label")])
    lines = ours.assign(usual_premium=alike.transform("median"))
    lines["above"] = lines["net_premium"] / lines["usual_premium"] - 1
    return lines[alike.transform("count") >= enough]


def _on_new_clients(
    ours: pd.DataFrame, enough: int, costs: "_Costs", near_best: float
) -> list[PriceFold]:
    """Work everything out again without one group of clients, the usual premium included, and see
    how much of the best profit that target gives for the group left out.
    """
    folds = []
    for left_out in client_folds(ours["client"]):
        lines = against_usual(ours, enough, ~left_out)
        decided = lines[lines["status"].isin(["Bound", "Lapsed"])]
        new = pd.Series(left_out, index=ours.index).loc[decided.index]
        known, unseen = _Curve(decided[~new], enough), _Curve(decided[new], enough)
        if min(len(known.level), len(unseen.level)) < 2:
            continue
        best = _best_range(known.level, known.rate, costs, near_best)
        folds.append(
            PriceFold(
                lines=int(new.sum()),
                target=best.target - 1,
                range_low=best.low - 1,
                range_high=best.high - 1,
                share_of_best=np.interp(best.target, *_shares(unseen.level, unseen.rate, costs)),
            )
        )
    return folds


class _Curve:
    """The share of decided lines that were accepted, at each price level."""

    def __init__(self, decided: pd.DataFrame, enough: int):
        edges = [-1.0, *PRICE_STEPS, np.inf]
        lines = decided.assign(
            step=pd.cut(decided["above"], edges, labels=False),
            level=1 + decided["above"],
            bound=decided["status"].eq("Bound"),
        )
        table = lines.groupby("step").agg(
            lines=("bound", "size"), level=("level", "median"), rate=("bound", "mean")
        )
        table = table[table["lines"] >= enough]
        by_client = lines.groupby(["client", "step"])["bound"]
        self._lines, self._bound = (
            counts.unstack(fill_value=0)[table.index].to_numpy(float)
            for counts in (by_client.size(), by_client.sum())
        )
        self.labels = [_label(edges[int(i)], edges[int(i) + 1]) for i in table.index]
        self.lines = table["lines"].to_numpy()
        self.level = table["level"].to_numpy()
        self.rate = table["rate"].to_numpy()

    def __call__(self, level) -> np.ndarray:
        return np.interp(level, self.level, self.rate)

    def resampled(self) -> np.ndarray:
        """The rates as they could have come out with other clients: draw as many clients as there
        are, each with all of its lines, again and again.
        """
        clients = len(self._lines)
        times = np.random.default_rng(0).multinomial(
            clients, np.full(clients, 1 / clients), _RESAMPLES
        )
        lines, bound = times @ self._lines, times @ self._bound
        return np.where(lines > 0, bound / np.maximum(lines, 1), self.rate)

    def steps(self) -> list[PriceStep]:
        rows = zip(self.labels, self.lines, self.level, self.rate, strict=True)
        return [PriceStep(label=a, lines=b, level=c, bind_rate=d) for a, b, c, d in rows]


def _label(low: float, high: float) -> str:
    def pct(edge: float) -> str:
        return f"{abs(edge) * 100:.3g}%"

    def side(edge: float) -> str:
        return f"{pct(edge)} {'above' if edge > 0 else 'below'}"

    if low == -1:
        return "below" if high == 0 else f"{'less' if high > 0 else 'more'} than {side(high)}"
    if high == np.inf:
        return f"more than {side(low)}" if low else "above"
    if low < 0 < high:
        return f"{side(low)} to {side(high)}"
    return f"{pct(high)} to {side(low)}" if high <= 0 else f"{pct(low)} to {side(high)}"


class _Costs(BaseModel):
    """Costs as a share of the usual premium. Commission follows the price, the others do not."""

    claims: float
    commission: float
    other: list[float]

    def margin(self, level, other: float, claims=None):
        claims = self.claims if claims is None else claims
        return level * (1 - self.commission) - claims - other


class _Best(BaseModel):
    """Price levels, where 1 is the usual premium."""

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
    "usual_premium",
    "above",
    "least_cut",
    "suggested_cut",
    "suggested_premium",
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
    level = 1 + dear["above"]
    # If this client's past claims repeat, is the cut still worth it? Uses the middle cost case.
    other = sorted(costs.other)[len(costs.other) // 2]
    claims = dear["loss_ratio_pct_prior"] / 100 * level
    now = curve(level) * costs.margin(level, other, claims)
    after = curve(best.target) * costs.margin(best.target, other, claims)
    return dear.assign(
        least_cut=1 - best.high / level,
        suggested_cut=1 - best.target / level,
        suggested_premium=(dear["usual_premium"] * best.target).round(2),
        check_claims_first=(after <= now) | (costs.margin(best.target, other, claims) <= 0),
        close_call=dear["above"] <= highest_top,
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
    group = decided[(decided["above"] > low) & (decided["above"] <= high)]
    if len(group) < enough:
        return None
    level = 1 + group["above"].to_numpy()
    near, far = (best.high, best.low) if low >= best.high - 1 else (best.low, best.high)
    now = [(curve(level) * costs.margin(level, other)).mean() for other in costs.other]
    after = [float(curve(best.target)) * costs.margin(best.target, other) for other in costs.other]
    return Move(
        label=_label(low, high),
        open_lines=int(((advice["above"] > low) & (advice["above"] <= high)).sum()),
        least=float(np.median(1 - near / level)),
        suggested=float(np.median(1 - best.target / level)),
        most=float(np.median(1 - far / level)),
        bind_now=float(curve(level).mean()),
        bind_after=float(curve(best.target)),
        profit_change=[b / a - 1 for a, b in zip(now, after, strict=True)],
    )


def _same_client(decided: pd.DataFrame, enough: int) -> list[Preference]:
    """Does the cheaper of two quotes to one client win, below and above the usual premium?"""
    lines = decided.assign(bound=decided["status"].eq("Bound"), lower_price=-decided["net_premium"])
    found = [
        preference(lines[chosen], name, "lower_price", enough)
        for name, chosen in (
            ("Both quotes at or below the usual premium", lines["above"] <= 0),
            ("Both quotes above the usual premium", lines["above"] > 0),
        )
    ]
    return [pair for pair in found if pair]


def signed(level: float) -> str:
    if round(level, 3) == 0:
        return "the usual premium"
    return f"{abs(level) * 100:.3g}% {'above' if level > 0 else 'below'} the usual premium"


def _describe(view: Pricing) -> list[Metric]:
    metrics = Metrics()
    metrics.add(
        "price.target",
        "target price: close to the best profit for every assumption on other costs",
        view.target,
        signed(view.target),
    )
    metrics.add(
        "price.target_low", "lower end of its 95% range", view.target_low, signed(view.target_low)
    )
    metrics.add(
        "price.target_high",
        "upper end of its 95% range",
        view.target_high,
        signed(view.target_high),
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
        signed(view.range_low),
    )
    metrics.add(
        "price.range_high",
        "highest price that is good enough for every assumption on other costs",
        view.range_high,
        signed(view.range_high),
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
                signed(value),
            )
    if view.folds:
        _describe_folds(metrics, view.folds)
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
            f"bind rate of bound and lapsed lines priced {step.label} the usual premium",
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
        "price.advice_lines", "valid open lines with a suggested lower premium", view.advice_lines
    )
    metrics.count("price.advice_quotes", "quotes that hold those lines", view.advice_quotes)
    metrics.count(
        "price.claims_first",
        "of those lines, how many need a look at the client's past claims before any cut",
        view.claims_first,
    )
    metrics.count(
        "price.close_calls",
        "of the valid open lines with a suggested lower premium, how many are so little above the "
        "good range that they may be inside it, given the 95% range of its highest price. Some of "
        "them also need the look at past claims",
        view.close_calls,
    )
    return metrics.items


def _describe_folds(metrics: Metrics, folds: list[PriceFold]) -> None:
    tried = "worked out again without one group of clients at a time"
    metrics.count("price.fold_runs", f"how often the target was {tried}", len(folds))
    for side, pick in (("lowest", min), ("highest", max)):
        target = pick(fold.target for fold in folds)
        metrics.add(
            f"price.fold_target_{side}", f"{side} target when {tried}", target, signed(target)
        )
        metrics.percent(
            f"price.fold_share_{side}",
            f"{side} profit per quote for the clients left out, at the target found without them, "
            "as a share of the best possible for them",
            pick(fold.share_of_best for fold in folds),
        )


def _describe_move(metrics: Metrics, id: str, move: Move, word: str, sign: int) -> None:
    where = f"lines {move.label} the usual premium"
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
