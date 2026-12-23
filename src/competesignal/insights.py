"""Let the LLM turn the figures into conclusions and actions.

The LLM writes {{metric_id}} where a figure belongs and code fills in the value,
so a conclusion cannot contain a number that the comparison did not produce.
"""

import re

from pydantic import BaseModel, ConfigDict, Field

from competesignal.clients import ClientView
from competesignal.comparison import Comparison
from competesignal.llm import LLMClient, LLMResult
from competesignal.metrics import Metric

_PLACEHOLDER = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Finding(_Answer):
    title: str = Field(description="The point in one short sentence")
    evidence: str = Field(description="One to three sentences with the figures behind it")
    action: str = Field(description="What the business should do, who does it, and on which quotes")
    limits: str = Field(description="When this does not apply, or what is still uncertain")


class Insights(_Answer):
    headline: str = Field(description="The most important message in one or two sentences")
    findings: list[Finding]


SYSTEM_PROMPT = """You advise the head of sales and underwriting at a commercial insurer. The goal \
is to raise the quote-to-bind rate: the share of quoted coverage lines that clients accept.

You receive figures that compare our premiums with competitors' premiums, by country and product \
line. Ids that start with "client." compare the quotes of one client with each other, to show what \
that client accepted and declined. This takes away differences in industry and client size. Write \
three to five findings, most useful first. One of them says what clients care about. Base every \
finding only on these figures.

Writing figures:
- Never type a digit or spell out a figure. Write the metric's id in double braces, such as \
{{our_lines}}, and the value will be filled in, including its unit or currency. This also applies \
to price band names and thresholds.
- Use only ids from the list.

What the figures can and cannot show:
- They show what happened together, not what caused it. Do not promise that a price change will \
raise the bind rate by some amount, and avoid words such as "because", "react" or "drives".
- Bind rates are ours. Some competitor documents are issued policies and others are quotes. They \
do not show how often competitors win, or that our quote lost.
- Counts are coverage lines, unless the meaning says quotes. One quote holds one to five lines. \
Never call a number of lines a number of quotes.
- A figure marked "no clear difference" may be chance. Say that it made no clear difference.
- "The same client" means the same name, country and industry. It may cover more than one company, \
so the figures describe clients as a group, not one named client.
- An open quote may still be valid or may have expired. The client can accept a valid one now. An \
expired one needs a new quote or should be closed.
- There are no claims or cost figures, so whether a lower price is still profitable is unknown. Do \
not recommend cutting prices across the board. Name the quotes to look at first.
- A competitor benchmark built on few lines is weak. Say so where it matters.
- The benchmark allows for country, product and industry. It does not allow for limit, deductible \
or client size, because larger clients may simply cost more to cover.

Write plain English for busy readers. Use short sentences and no jargon. Say "open" for quotes \
that are neither accepted nor lost.
"""


def write_insights(
    client: LLMClient, comparison: Comparison, clients: ClientView
) -> LLMResult[Insights]:
    metrics = [*comparison.metrics, *clients.metrics]
    figures = "\n".join(f"{m.id} | {m.description} | {m.text}" for m in metrics)
    missing = [
        f"{p.country} {p.product_line} ({p.competitor_lines} competitor lines)"
        for p in comparison.positions
        if not p.enough_data
    ]
    content = f"id | meaning | value\n{figures}\n\nToo little competitor data to compare: "
    content += ", ".join(missing) or "none"
    known = {metric.id for metric in metrics}
    return client.ask(
        task="insights",
        item="comparison",
        system=SYSTEM_PROMPT,
        content=content,
        schema=Insights,
        check=lambda insights: check_figures(insights, known),
    )


def check_figures(insights: Insights, known_ids: set[str]) -> None:
    """Raise ValueError for an unknown id or a number the LLM typed itself."""
    if not insights.findings:
        raise ValueError("there are no findings")
    for text in _texts(insights):
        unknown = [id for id in _PLACEHOLDER.findall(text) if id not in known_ids]
        if unknown:
            raise ValueError(f"unknown metric ids: {unknown}")
        rest = _PLACEHOLDER.sub("", text)
        if re.search(r"\d", rest):
            raise ValueError(f"a figure was typed instead of a metric id: {text!r}")
        if "{" in rest or "}" in rest:
            raise ValueError(f"broken braces: {text!r}")


def fill_figures(insights: Insights, metrics: list[Metric]) -> Insights:
    """Replace every metric id with its value."""
    values = {metric.id: metric.text for metric in metrics}

    def fill(text: str) -> str:
        return _PLACEHOLDER.sub(lambda match: values[match[1]], text)

    return Insights(
        headline=fill(insights.headline),
        findings=[
            Finding(**{name: fill(text) for name, text in finding.model_dump().items()})
            for finding in insights.findings
        ],
    )


def _texts(insights: Insights) -> list[str]:
    return [insights.headline] + [
        text for finding in insights.findings for text in finding.model_dump().values()
    ]
