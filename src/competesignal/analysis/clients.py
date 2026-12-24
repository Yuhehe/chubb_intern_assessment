"""What the same client accepted and declined, to see what clients care about.

Comparing the quotes of one client with each other takes away the differences between clients,
such as industry and size. What is left is how an accepted quote differs from a lapsed one.
"""

import re
import unicodedata

import numpy as np
import pandas as pd
from pydantic import BaseModel

from competesignal.analysis.metrics import Metric, Metrics, difference, slug
from competesignal.config import ComparisonSettings

NEED = ["client", "product_line"]
_SHORT_FORMS = {"company": "co", "limited": "ltd", "sendirian": "sdn", "berhad": "bhd"}
_YEAR = 365


class Preference(BaseModel):
    """Of two quotes to one client for one product, one accepted and one lapsed and different in
    this respect: how often the accepted one is the one named. 50% means it makes no difference.
    """

    name: str
    share: float
    low: float  # 95% interval
    high: float
    needs: int  # Client and product combinations with both an accepted and a lapsed quote

    @property
    def matters(self) -> bool:
        """Further from 50% than three standard errors. About thirty such shares are looked at, so
        with two standard errors one or two would look clear by chance.
        """
        error = (self.high - self.low) / 2 / 1.96
        return abs(self.share - 0.5) > 3 * error


class MatchedBand(BaseModel):
    """Our lines by price against what a competitor asked the same client."""

    label: str
    lines: int
    bind_rate: float | None


class ClientView(BaseModel):
    clients: int
    terms: list[Preference]
    price_by_group: list[Preference]
    price_difference: float | None  # Accepted against lapsed, same client and product
    matched_lines: int
    matched_clients: int
    matched_documents: int
    bands: list[MatchedBand]
    policy_documents: int  # Competitor documents with a policy number: the client bought the cover
    policy_lines: int
    policy_lines_also_ours: int  # Same client, product and time, and our quote was accepted too
    policy_bind_rate: float | None  # Our bind rate on lines matched to an issued policy
    metrics: list[Metric]


def client_key(name: str) -> str:
    """The name without case, punctuation and spelled-out forms, because spelling varies."""
    text = unicodedata.normalize("NFKC", name).casefold().replace("&", " and ")
    return " ".join(_SHORT_FORMS.get(word, word) for word in re.findall(r"\w+", text))


def study_clients(
    ours: pd.DataFrame, competitors: pd.DataFrame, settings: ComparisonSettings
) -> tuple[ClientView, pd.DataFrame]:
    """Return the figures, and our lines next to a competitor's price for the same client."""
    ours = with_client(ours)
    ours["bound"] = ours["status"].eq("Bound")
    decided = _terms(ours[ours["status"].isin(["Bound", "Lapsed"])])
    usable = with_client(competitors[competitors["price_is_comparable"].astype(bool)])
    usable["policy_issued"] = usable["policy_number"].notna()
    pairs = _same_client(ours, usable)
    nearby = pairs[pairs["days_apart"].abs() <= settings.match_days]
    # Each of our lines counts once, against the competitor quote closest in time.
    matches = nearby.sort_values(
        ["days_apart", "source_file", "line_no"], key=lambda c: c.abs() if c.dtype == int else c
    ).drop_duplicates("coverage_id")

    issued = usable[usable["policy_issued"]]
    overlapping = pairs[
        pairs["policy_issued"] & pairs["bound"] & (pairs["days_apart"].abs() < _YEAR)
    ]
    on_policy = matches[matches["policy_issued"]]
    enough = settings.min_our_lines
    view = ClientView(
        clients=ours["client"].nunique(),
        terms=_all_terms(decided, enough),
        price_by_group=_price_by_group(decided, enough),
        price_difference=_price_difference(decided),
        matched_lines=len(matches),
        matched_clients=matches["client"].nunique(),
        matched_documents=matches["source_file"].nunique(),
        bands=_bands(matches, settings),
        policy_documents=issued["source_file"].nunique(),
        policy_lines=len(issued),
        policy_lines_also_ours=len(overlapping.drop_duplicates(["source_file", "line_no"])),
        policy_bind_rate=_rate(on_policy["bound"], enough),
        metrics=[],
    )
    view.metrics = _describe(view, settings)
    return view, matches[_MATCH_COLUMNS].sort_values(["source_file", "line_no", "coverage_id"])


def with_client(lines: pd.DataFrame) -> pd.DataFrame:
    """Industry is part of the client: a few names are shared by firms in different industries."""
    names = lines["insured_name"].fillna("").map(client_key)
    return lines.assign(client=lines["country"] + "|" + names + "|" + lines["industry_label"])


# In every column, a higher value is more of what the name says.
_TERMS = {
    "Lower price": "lower_price",
    "Higher limit": "higher_limit",
    "Lower deductible": "lower_deductible",
    "Through a broker, not online": "by_broker",
    "On the website, not in the mobile app": "on_website",
    "Paid in instalments": "instalments",
    "With a named discount": "discount",
    "Renewal, not new business": "renewal",
}


def _terms(lines: pd.DataFrame) -> pd.DataFrame:
    return lines.assign(
        lower_price=-lines["net_premium"],
        higher_limit=lines["coverage_limit"],
        lower_deductible=-lines["deductible"],
        by_broker=lines["channel"].eq("Broker-Assisted").astype(float),
        on_website=lines["channel"].map({"Web Self-Serve": 1.0, "Mobile App": 0.0}),
        instalments=lines["payment_term"].eq("Instalment").astype(float),
        # The workbook says "None" for no scheme, which pandas reads as a missing value.
        discount=lines["discount_scheme"].fillna("None").ne("None").astype(float),
        renewal=lines["renewal_flag"].eq("Renewal").astype(float),
    )


def _all_terms(decided: pd.DataFrame, enough: int) -> list[Preference]:
    found = [preference(decided, name, column, enough) for name, column in _TERMS.items()]
    same_limit = preference(
        decided, "Lower price, same limit", "lower_price", enough, [*NEED, "coverage_limit"]
    )
    return [term for term in (*found[:1], same_limit, *found[1:]) if term]


def _price_by_group(decided: pd.DataFrame, enough: int) -> list[Preference]:
    found = [
        preference(group, f"{title}: {name}", "lower_price", enough)
        for column, title in (
            ("sme_size_band", "Client size"),
            ("channel", "Channel"),
            ("country", "Country"),
            ("product_line", "Product"),
        )
        for name, group in decided.groupby(column)
    ]
    return [group for group in found if group]


def _accepted_and_lapsed(decided: pd.DataFrame, column: str, same=NEED) -> pd.DataFrame:
    """Every accepted line next to every lapsed line for the same need."""
    lines = decided.dropna(subset=column)[[*same, column, "bound"]]
    accepted, lapsed = (lines[lines["bound"].eq(flag)].drop(columns="bound") for flag in (1, 0))
    return accepted.merge(lapsed, on=same, suffixes=("_accepted", "_lapsed"))


def preference(
    decided: pd.DataFrame, name: str, column: str, enough: int, same=NEED
) -> Preference | None:
    pairs = _accepted_and_lapsed(decided, column, same)
    by_need = [pairs[key] for key in same]
    more = (pairs[f"{column}_accepted"] > pairs[f"{column}_lapsed"]).groupby(by_need).mean()
    less = (pairs[f"{column}_accepted"] < pairs[f"{column}_lapsed"]).groupby(by_need).mean()
    # Each need counts once, however many quotes it had. Dividing need by need instead would lift
    # the share of rare terms above 50% even if they made no difference.
    different = more + less
    if (different > 0).sum() < enough:
        return None
    share = float(more.sum() / different.sum())
    # Several needs of one client are not independent, so the margin is calculated by client.
    by_client = (more - share * different).groupby("client").sum()
    margin = 1.96 * float(np.sqrt((by_client**2).sum()) / different.sum())
    return Preference(
        name=name,
        share=share,
        low=share - margin,
        high=share + margin,
        needs=int((different > 0).sum()),
    )


def _price_difference(decided: pd.DataFrame) -> float | None:
    pairs = _accepted_and_lapsed(decided, "net_premium")
    if pairs.empty:
        return None
    ratio = np.log(pairs["net_premium_accepted"] / pairs["net_premium_lapsed"])
    return float(np.exp(ratio.groupby([pairs[key] for key in NEED]).mean().mean()) - 1)


_MATCH_COLUMNS = [
    "insured_name",
    "country",
    "industry_label",
    "product_line",
    "currency",
    "quote_id",
    "coverage_id",
    "net_premium",
    "status",
    "quote_valid_until",
    "period_of_insurance_from",
    "insurer",
    "premium_net",
    "gap",
    "days_apart",
    "policy_issued",
    "effective_date",
    "expiry_date",
    "source_file",
    "line_no",
]


def _same_client(ours: pd.DataFrame, usable: pd.DataFrame) -> pd.DataFrame:
    """Our lines next to every competitor line for the same client and product."""
    theirs = usable[
        [
            *NEED,
            "insurer",
            "premium_net",
            "policy_issued",
            "effective_date",
            "expiry_date",
            "source_file",
            "line_no",
        ]
    ]
    pairs = ours.merge(theirs, on=NEED)
    ours_start, theirs_start = (
        pd.to_datetime(pairs[column]) for column in ("period_of_insurance_from", "effective_date")
    )
    pairs["days_apart"] = (ours_start - theirs_start).dt.days
    pairs["gap"] = pairs["net_premium"] / pairs["premium_net"] - 1
    return pairs


def _bands(matches: pd.DataFrame, settings: ComparisonSettings) -> list[MatchedBand]:
    edge = settings.review_above
    text = f"{edge * 100:g}%"
    gap = matches["gap"]
    return [
        MatchedBand(
            label=label,
            lines=int(chosen.sum()),
            bind_rate=_rate(matches.loc[chosen, "bound"], settings.min_our_lines),
        )
        for label, chosen in (
            (f"more than {text} cheaper", gap < -edge),
            (f"within {text}", gap.between(-edge, edge)),
            (f"more than {text} dearer", gap > edge),
        )
    ]


def _rate(bound: pd.Series, enough: int) -> float | None:
    return float(bound.mean()) if len(bound) >= enough else None


def _describe(view: ClientView, settings: ComparisonSettings) -> list[Metric]:
    metrics = Metrics()
    metrics.count("client.count", "clients in our data (name, country and industry)", view.clients)
    for term in view.terms:
        metrics.percent(
            f"client.{slug(term.name)}",
            f"same client and product, one quote accepted and one lapsed: how often the accepted "
            f"one was the one with '{term.name}' (50% = makes no difference; "
            f"{'clear' if term.matters else 'no clear'} difference)",
            term.share,
        )
    if view.terms:
        metrics.count(
            "client.needs",
            "client and product combinations with an accepted and a lapsed quote",
            view.terms[0].needs,
        )
    if view.price_difference is not None:
        metrics.add(
            "client.price_difference",
            "same client and product: accepted quotes against lapsed ones, on average",
            view.price_difference,
            difference(view.price_difference),
        )
    for group in view.price_by_group:
        metrics.percent(
            f"client.price.{slug(group.name)}",
            f"{group.name}: how often the accepted quote was the cheaper one, same client and "
            "product (50% = price makes no difference)",
            group.share,
        )
    metrics.count(
        "match.lines", "our lines with a competitor price for that client", view.matched_lines
    )
    metrics.count("match.clients", "clients behind those lines", view.matched_clients)
    for number, band in enumerate(view.bands, start=1):
        where = f"our price {band.label}, compared with a competitor's for the same client"
        metrics.count(f"match.band{number}.lines", f"{where}: lines", band.lines)
        metrics.percent(f"match.band{number}.bind", f"{where}: bind rate", band.bind_rate)
    metrics.count(
        "match.policy_documents",
        "competitor documents with a policy number, which means that the cover was issued",
        view.policy_documents,
    )
    metrics.count("match.policy_lines", "coverage lines in those documents", view.policy_lines)
    metrics.count(
        "match.policy_lines_also_ours",
        "of those lines, how many where a client of that name also bound the same product with us "
        "for an overlapping period",
        view.policy_lines_also_ours,
    )
    return metrics.items
