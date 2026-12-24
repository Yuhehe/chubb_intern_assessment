"""Which fields of the workbook go with acceptance once the price is allowed for?

Nobody picks the fields. Every field known before the client decides is tested, so a link that
nobody thought of can still turn up. A logistic regression starts with price, country, product and
industry. The field that adds most is taken in, and the rest are tested again, until none is left
that adds more than chance would. The same search shows which fields go with a higher premium.

Two checks guard against links that only fit these clients. The search is run again without one
group of clients at a time, and the models are scored on that group. And it is run on made-up
outcomes in which only price, country, product and industry count, to see how often it raises a
false alarm.

A flexible model (boosted trees) that sees every field is the control: if it predicts new clients
no better than the short list, the list misses little.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.stats import chi2
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from competesignal.analysis.clients import with_client
from competesignal.analysis.folds import client_folds
from competesignal.analysis.metrics import Metric, Metrics, slug
from competesignal.analysis.pricing import PRICE_STEPS, against_usual
from competesignal.config import ComparisonSettings

# Known only once the client has decided, so they cannot explain the decision.
_AFTERWARDS = {"status", "quote_status_overall", "policy_number", "days_in_funnel"}
# The price in another form. Price is already allowed for.
_PRICE = {
    "quoted_premium",
    "net_premium",
    "tax_amount",
    "commission_amount",
    "rate_percent",
    "total_premium",
}
_ALWAYS = ["country", "product_line", "industry_label"]
_MOST_GROUPS = 30  # A text field with more values is a name or a number, not a group.
_CHANCE = 0.01  # At most 1 run in 100 takes in a field that only looks linked.
_MADE_UP = 500  # Made-up outcomes for the false alarm check


class Link(BaseModel):
    """A field that goes with acceptance, or with the premium, all else that was found equal."""

    field: str
    highest: str  # The group with the highest value
    high: float
    lowest: str
    low: float


class Ranking(BaseModel):
    """How often a model ranks an accepted line above a lapsed one. 0.5 is guessing."""

    new: float  # For clients it has not seen
    seen: float  # For the clients it learned from. Much higher means that it learned them by heart.


class Factors(BaseModel):
    lines: int
    tested: list[str]
    acceptance: list[Link]  # Strongest first. Values are bind rates of bound and lapsed lines.
    premium: list[Link]  # Values are differences from the average premium.
    acceptance_same_as: list[str]  # Linked at first, but not once `acceptance` is allowed for
    premium_same_as: list[str]
    ranking_price: Ranking  # Price, country, product and industry only
    ranking_found: Ranking  # With the fields found
    ranking_all: Ranking  # Boosted trees with every field
    fold_fields: list[list[str]]  # Linked with acceptance, without one group of clients at a time
    false_alarms: float  # Share of made-up outcomes without any such link where one was found
    metrics: list[Metric]

    @property
    def folds_with_same_fields(self) -> int:
        same = {link.field for link in self.acceptance}
        return sum(set(fields) == same for fields in self.fold_fields)


def study_factors(fields: pd.DataFrame, settings: ComparisonSettings) -> Factors:
    """`fields` has one row per coverage line and every column of the workbook."""
    lines = with_client(against_usual(fields, settings.min_our_lines)).reset_index(drop=True)
    groups = _groups(lines.drop(columns=["usual_premium", "above", "client"]))
    market = np.column_stack([_flags(lines[name]) for name in _ALWAYS])

    # Against the average of the same country, product and industry, as a logarithm.
    alike = lines[_ALWAYS].agg("|".join, axis=1)
    premium = np.log(lines["net_premium"])
    premium = (premium - premium.groupby(alike).transform("mean")).to_numpy()
    cells = _flags(alike)
    dearer, dearer_same = _search(premium, cells, groups, _straight_line)
    premium_links = _links(premium, cells, groups, dearer, _straight_line, settings.min_our_lines)

    closed = lines["status"].isin(["Bound", "Lapsed"]).to_numpy()
    decided = lines[closed]
    groups = {name: group[closed] for name, group in groups.items()}
    accepted = decided["status"].eq("Bound").to_numpy(float)
    price = pd.cut(decided["above"], [-1, *PRICE_STEPS, np.inf]).astype(str)
    start = np.column_stack([_flags(price), decided["above"].clip(-0.5, 1), market[closed]])
    found, same = _search(accepted, start, groups, _logistic)
    acceptance = _links(accepted, start, groups, found, _logistic, settings.min_our_lines)
    fold_fields, ranking = _on_new_clients(accepted, start, groups, decided)
    view = Factors(
        lines=len(decided),
        tested=[_name(name) for name in groups],
        acceptance=acceptance,
        premium=[
            link.model_copy(
                update={"high": float(np.expm1(link.high)), "low": float(np.expm1(link.low))}
            )
            for link in premium_links
        ],
        acceptance_same_as=[_name(name) for name in same],
        premium_same_as=[_name(name) for name in dearer_same],
        ranking_price=ranking[0],
        ranking_found=ranking[1],
        ranking_all=ranking[2],
        fold_fields=fold_fields,
        false_alarms=_false_alarms(accepted, start, groups),
        metrics=[],
    )
    view.metrics = _describe(view)
    return view


def _name(column: str) -> str:
    return column.replace("_", " ")


def _groups(lines: pd.DataFrame) -> dict[str, pd.Series]:
    """Every usable field, cut into a few groups. Numbers become fifths and dates become months."""
    found = {}
    for name in lines.columns.difference([*_AFTERWARDS, *_PRICE, *_ALWAYS], sort=False):
        values = lines[name]
        if pd.api.types.is_numeric_dtype(values):
            group = values if values.nunique() <= 8 else _fifths(values)
        else:
            days = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
            if values.notna().any() and days.notna().equals(values.notna()):
                group = days.dt.strftime("%Y-%m")
            elif values.nunique() <= _MOST_GROUPS:
                group = values
            else:
                continue
        text = group.map(lambda v: f"{v:g}" if isinstance(v, int | float) else str(v))
        text = text.where(values.notna(), "not stated").astype(str)
        if text.nunique() > 1:
            found[name] = text
    return found


def _fifths(values: pd.Series) -> pd.Series:
    parts = pd.qcut(values, 5, duplicates="drop")
    return parts.cat.rename_categories(
        lambda part: f"{max(part.left, values.min()):g} to {part.right:g}"
    )


def _flags(group: pd.Series) -> np.ndarray:
    return pd.get_dummies(group, drop_first=True).to_numpy(float)


def _logistic(known: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The expected outcome of every line, and how much it varies by chance."""
    model = LogisticRegression(alpha=1e-6, max_iter=500).fit(known, outcome)
    expected = model.predict_proba(known)[:, 1]
    return expected, expected * (1 - expected)


def _straight_line(known: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    table = np.column_stack([np.ones(len(known)), known])
    expected = table @ np.linalg.lstsq(table, outcome, rcond=None)[0]
    return expected, np.full(len(known), np.var(outcome - expected))


def _search(outcome, known, groups, fit) -> tuple[list[str], list[str]]:
    """The fields that add something, and those that only looked linked at first."""
    found: list[str] = []
    linked_at_first: list[str] = []
    limit = _limit(groups)
    while True:
        expected, spread = fit(known, outcome)
        chance = {
            name: _chance(outcome - expected, spread, known, _flags(group))
            for name, group in groups.items()
            if name not in found
        }
        linked = [name for name, value in chance.items() if value < limit]
        if not found:
            linked_at_first = linked
        if not linked:
            return found, [name for name in linked_at_first if name not in found]
        best = min(linked, key=chance.get)
        found.append(best)
        known = np.column_stack([known, _flags(groups[best])])


def _limit(groups) -> float:
    return _CHANCE / max(len(groups), 1)


def _chance(left_over, spread, known, field) -> np.ndarray:
    """How likely such a link is by chance alone (score test). 1 if the field says nothing new.

    `left_over` has one row per line, and a column for each outcome if there are several.
    """
    table = np.column_stack([np.ones(len(known)), known])
    weighted = table * spread[:, None]
    shared = weighted.T @ field
    explained = shared.T @ np.linalg.pinv(weighted.T @ table, hermitian=True)
    variance = (field * spread[:, None]).T @ field - explained @ shared
    values, vectors = np.linalg.eigh(variance)
    new = values > 1e-6 * max(float(np.abs((field.T * spread) @ field).max(initial=0)), 1e-12)
    pull = vectors[:, new].T @ (field.T @ left_over - explained @ (table.T @ left_over))
    return chi2.sf((pull.T**2 / values[new]).sum(axis=-1), max(int(new.sum()), 1))


def _links(outcome, known, groups, found, fit, enough) -> list[Link]:
    """The groups of each field at both ends, with price and the other fields allowed for."""
    links = []
    for name in found:
        others = [_flags(groups[other]) for other in found if other != name]
        expected, _ = fit(np.column_stack([known, *others]), outcome)
        left_over = pd.Series(outcome - expected, index=groups[name].index)
        sizes = left_over.groupby(groups[name]).size()
        levels = left_over.groupby(groups[name]).mean()[sizes >= enough] + outcome.mean()
        if len(levels) > 1:
            links.append(
                Link(
                    field=_name(name),
                    highest=str(levels.idxmax()),
                    high=float(levels.max()),
                    lowest=str(levels.idxmin()),
                    low=float(levels.min()),
                )
            )
    return links


def _on_new_clients(accepted, start, groups, decided) -> tuple[list[list[str]], list[Ranking]]:
    """Search again without one group of clients at a time, and score the models on that group."""
    codes = [group.astype("category").cat.codes for group in groups.values()]
    market = [decided[name].astype("category").cat.codes for name in _ALWAYS]
    everything = np.column_stack([decided["above"], *market, *codes])
    fields, new, seen = [], np.zeros((3, len(accepted))), []
    for left_out in client_folds(decided["client"]):
        known = ~left_out
        found, _ = _search(
            accepted[known],
            start[known],
            {name: group[known] for name, group in groups.items()},
            _logistic,
        )
        fields.append([_name(name) for name in found])
        regression = LogisticRegression(alpha=1e-6, max_iter=500)
        trees = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=0.05, max_leaf_nodes=15, random_state=0
        )
        for number, (model, table) in enumerate(
            [
                (regression, start),
                (regression, np.column_stack([start, *[_flags(groups[name]) for name in found]])),
                (trees, everything),
            ]
        ):
            score = model.fit(table[known], accepted[known]).predict_proba(table)[:, 1]
            new[number][left_out] = score[left_out]
            seen.append((number, roc_auc_score(accepted[known], score[known])))
    return fields, [
        Ranking(
            new=roc_auc_score(accepted, new[number]),
            seen=np.mean([score for model, score in seen if model == number]),
        )
        for number in range(3)
    ]


def _false_alarms(accepted, start, groups) -> float:
    """Make up outcomes in which only price, country, product and industry count, and see how often
    some field still looks linked.
    """
    expected, spread = _logistic(start, accepted)
    random = np.random.default_rng(0)
    left_over = (random.random((len(accepted), _MADE_UP)) < expected[:, None]) - expected[:, None]
    alarm = np.zeros(_MADE_UP, dtype=bool)
    for group in groups.values():
        alarm |= _chance(left_over, spread, start, _flags(group)) < _limit(groups)
    return float(alarm.mean())


def _describe(view: Factors) -> list[Metric]:
    metrics = Metrics()
    metrics.count(
        "field.tested",
        "fields of our workbook tested for a link with acceptance and with the premium",
        len(view.tested),
    )
    metrics.count(
        "field.acceptance",
        "of those, fields that go with acceptance at the same price, country, product and industry",
        len(view.acceptance),
    )
    for link in view.acceptance:
        id = f"field.{slug(link.field)}"
        where = f"{link.field}, at the same price, country, product and industry"
        metrics.add(f"{id}.best", f"{where}: group accepted most", link.highest, link.highest)
        metrics.percent(f"{id}.best_bind", f"{where}: bind rate of that group", link.high)
        metrics.add(f"{id}.worst", f"{where}: group accepted least", link.lowest, link.lowest)
        metrics.percent(f"{id}.worst_bind", f"{where}: bind rate of that group", link.low)
    for link in view.premium:
        id = f"field.{slug(link.field)}"
        where = f"our premium by {link.field}, same country, product and industry"
        metrics.add(f"{id}.dearest", f"{where}: dearest group", link.highest, link.highest)
        metrics.add(
            f"{id}.dearest_gap",
            f"{where}: dearest group against the average",
            link.high,
            _against_average(link.high),
        )
        metrics.add(f"{id}.cheapest", f"{where}: cheapest group", link.lowest, link.lowest)
        metrics.add(
            f"{id}.cheapest_gap",
            f"{where}: cheapest group against the average",
            link.low,
            _against_average(link.low),
        )
    for name, meaning, ranking in (
        ("price", "a model with only price, country, product and industry", view.ranking_price),
        ("found", "the same model with the linked fields added", view.ranking_found),
        ("all", "a flexible model that sees every field", view.ranking_all),
    ):
        metrics.percent(
            f"field.ranking_{name}",
            f"how often {meaning} ranks an accepted line above a lapsed one, for clients it has "
            "not seen (50% = guessing)",
            ranking.new,
        )
    metrics.count(
        "field.fold_runs",
        "how often the search was run again without one group of clients",
        len(view.fold_fields),
    )
    metrics.count(
        "field.fold_same",
        "of those, how many found the same fields linked with acceptance",
        view.folds_with_same_fields,
    )
    metrics.percent(
        "field.false_alarms",
        "share of made-up outcomes, in which only price, country, product and industry count, "
        "where the search still found a linked field",
        view.false_alarms,
    )
    return metrics.items


def _against_average(gap: float) -> str:
    return f"{abs(gap):.1%} {'above' if gap > 0 else 'below'} average"


def unlinked(view: Factors) -> str:
    """The fields with no link, in words for the model that writes the conclusions."""
    linked = {link.field for link in view.acceptance}
    dearer = {link.field for link in view.premium}
    parts = [
        (
            "Fields that go with acceptance only through the linked fields above",
            view.acceptance_same_as,
        ),
        (
            "Fields with no clear link to acceptance",
            [f for f in view.tested if f not in linked and f not in view.acceptance_same_as],
        ),
        (
            "Fields with no clear link to our premium",
            [f for f in view.tested if f not in dearer and f not in view.premium_same_as],
        ),
    ]
    return "\n".join(f"{title}: {', '.join(names) or 'none'}" for title, names in parts)
