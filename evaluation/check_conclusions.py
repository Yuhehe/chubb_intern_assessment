"""Do the conclusions follow the data, or would the system say the same whatever happened?

    uv run python evaluation/check_conclusions.py

Our quotes keep their prices and terms, but the clients' decisions are made up, so the right answer
is known and differs from the real one. The system then draws its conclusions as usual, and a model
marks each known fact as said, missing or contradicted. Costs $1.10 to $1.70; a repeat is free.
"""

import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from competesignal.analysis.clients import study_clients
from competesignal.analysis.comparison import compare
from competesignal.analysis.factors import study_factors
from competesignal.analysis.pricing import against_competitors, study_prices
from competesignal.config import load_settings
from competesignal.llm import LLMClient
from competesignal.reporting.insights import write_insights
from competesignal.tables.master import load_fields

SETTINGS = load_settings(Path(__file__).parent.parent / "config.toml")


def cheaper_always_wins(lines: pd.DataFrame, gap: pd.Series) -> pd.Series:
    """Every step down in price wins clients, who also want a low deductible and one excess type."""
    alike = lines.groupby(["country", "product_line"])["deductible"]
    low_deductible = np.sign(alike.transform("median") - lines["deductible"])
    aggregate = np.where(lines["excess_type"].eq("Annual Aggregate"), 1.3, -0.6)
    return 0.55 - 6 * gap.clip(-0.4, 0.5) + 0.7 * low_deductible + aggregate


def price_does_not_matter(lines: pd.DataFrame, gap: pd.Series) -> pd.Series:
    """Only the size of the client counts."""
    return lines["sme_size_band"].map({"Micro": -0.6, "Small": 0.3, "Medium": 1.2})


WORLDS: dict[Callable, list[str]] = {
    cheaper_always_wins: [
        "Clients accept more at every step down in price, also far below competitors' prices.",
        "Clients accept a lower deductible more often.",
        "The type of excess goes with acceptance: annual aggregate is accepted most.",
    ],
    price_does_not_matter: [
        "Our price makes no clear difference to whether a client accepts.",
        "There is no reason to cut the price of dear quotes.",
        "Client size goes with acceptance: medium clients accept most, micro clients least.",
    ],
}


class Mark(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact: str
    verdict: Literal["said", "missing", "contradicted"]
    quote: str = Field(description="The words in the report that show it, or empty")


class Marks(BaseModel):
    model_config = ConfigDict(extra="forbid")

    marks: list[Mark]


def client(model: str) -> LLMClient:
    paths = SETTINGS.paths
    return LLMClient(
        model, SETTINGS.llm, paths.cache_dir, paths.output_dir / "evaluation_usage.jsonl"
    )


def decide(lines: pd.DataFrame, gap: pd.Series, world: Callable) -> pd.DataFrame:
    """Bound and lapsed lines get a new outcome. Open lines stay open."""
    chance = 1 / (1 + np.exp(-world(lines, gap)))
    bound = np.random.default_rng(1).random(len(lines)) < chance
    closed = lines["status"].isin(["Bound", "Lapsed"])
    new = lines["status"].where(~closed, np.where(bound, "Bound", "Lapsed"))
    return lines.assign(status=new)


def check(world: Callable, lines: pd.DataFrame, competitors: pd.DataFrame):
    usable = competitors[competitors["price_is_comparable"].astype(bool)]
    gap = against_competitors(lines, usable, SETTINGS.comparison)["gap"]
    ours = decide(lines, gap, world)
    pricing, _ = study_prices(ours, competitors, SETTINGS.comparison, SETTINGS.pricing)
    conclusions, drafts, reviews = write_insights(
        client(SETTINGS.llm.write_model),
        compare(ours, competitors, SETTINGS.comparison)[0],
        study_clients(ours, competitors, SETTINGS.comparison)[0],
        pricing,
        study_factors(ours, SETTINGS.comparison),
    )
    marks = client(SETTINGS.llm.write_model).ask(
        task="mark conclusions",
        item=world.__name__,
        system="Mark each fact by what the report says about it: said, missing or contradicted. "
        "It is contradicted if any statement or advice in the report goes against it.",
        content="Facts:\n"
        + "\n".join(WORLDS[world])
        + f"\n\nReport:\n{conclusions.model_dump_json(include={'headline', 'findings'}, indent=1)}",
        schema=Marks,
    )
    return conclusions, marks.value.marks, [*drafts, *reviews, marks]


def main() -> int:
    lines = load_fields(SETTINGS.paths.master_data)
    competitors = pd.read_csv(SETTINGS.paths.output_dir / "competitor_lines.csv")
    with ThreadPoolExecutor() as pool:
        answers = list(pool.map(lambda world: check(world, lines, competitors), WORLDS))
    wrong = 0
    for world, (conclusions, marks, calls) in zip(WORLDS, answers, strict=True):
        cost = sum(call.full_cost_usd or 0 for call in calls)
        print(f"\n{world.__name__}: {world.__doc__}")
        print(f"  {len(calls)} calls, ${cost:.2f}. Headline: {conclusions.headline}")
        for problem in conclusions.rejected:
            print(f"  corrected on the way: {problem.statement}")
        for mark in marks:
            print(f"  {mark.verdict:<12} {mark.fact}  [{mark.quote}]")
        wrong += sum(mark.verdict == "contradicted" for mark in marks)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
