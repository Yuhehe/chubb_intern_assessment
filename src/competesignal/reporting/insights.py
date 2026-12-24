"""Let the LLM turn the figures into conclusions and actions, and check them against the figures.

The LLM writes {{metric_id}} where a figure belongs and code fills in the value, so a conclusion
cannot contain a number that the analysis did not produce. A second call then compares every
statement with the figures, and the draft is written again if one of them is wrong.

The prompts explain the terms and how to word things honestly. They must not say what the figures
show: that is for the model to find out. evaluation/check_conclusions.py tests this on made-up data.
"""

import re

from pydantic import BaseModel, ConfigDict, Field

from competesignal.analysis.clients import ClientView
from competesignal.analysis.comparison import Comparison
from competesignal.analysis.factors import Factors, unlinked
from competesignal.analysis.metrics import Metric
from competesignal.analysis.pricing import Pricing
from competesignal.llm import LLMClient, LLMResult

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


class Problem(_Answer):
    finding: str = Field(description="The title of the finding, or 'headline'")
    statement: str = Field(description="The words that are wrong, copied from the draft")
    reason: str = Field(description="What the figures show instead, in one or two sentences")


class Review(_Answer):
    problems: list[Problem]


class Conclusions(Insights):
    """What goes on the page."""

    rejected: list[Problem]  # Found in earlier drafts and written again
    open_problems: list[Problem]  # Still there after the last draft. A person has to look.


_FIGURES = """You receive a list of figures. Each has an id, a meaning and a value.
- Ids that start with "client." or "match." compare quotes of one client, or our price with a \
competitor's price for the same client.
- Ids that start with "price." estimate which price against competitors gives close to the best \
profit, and which open quotes are dearer than that.
- Ids that start with "field." come from a model that tested every field of our workbook for a \
link with acceptance and with our premium.
- The other ids compare our premiums with competitors' and count our quotes.
- The "benchmark" is what competitors charge for the same country, product and industry, worked \
out from the documents that brokers uploaded. "Our usual premium" is the median of our own quotes \
for the same three. It only serves to cross-check the list of quotes to re-price.

What the figures can and cannot show:
- They show what happened together, not what caused it.
- Bind rates are ours. The data do not show how often competitors win, or whom a client chose \
instead of us.
- Counts are coverage lines, unless the meaning says quotes. A quote can hold several lines.
- A figure marked "no clear difference" may be chance.
- The target and the good price range are estimates with a margin of error. A quote just \
outside the good range may be inside it.
- Some results were worked out again without one group of clients at a time and tried on that \
group. This shows if they hold for other clients, not what causes them.
- "The same client" means the same name, country and industry. It may cover more than one company.
- An open quote may still be valid or may have expired. The client can accept a valid one now. An \
expired one needs a new quote or should be closed.
- Costs are only partly known. Past claims and commission are in the data. Other costs are \
assumptions, and past claims may not repeat.
- Each country has two gaps. The first compares both sides before tax. The second adds our tax to \
our premium only.
- There are two lists of open quotes, both against the competitor benchmark. The re-pricing list \
holds valid lines above the good price range, with a suggested premium. It is the list to work \
from. The review list holds lines above a threshold set by a person, valid or expired, without a \
suggested premium. A valid line can be on both lists, so never treat them as separate work.
- Thresholds and price bands were set by a person.
- A competitor benchmark built on few lines is weak.
- The benchmark allows for country, product and industry. It does not allow for limit, deductible \
or client size.
"""

SYSTEM_PROMPT = f"""You advise the head of sales and underwriting at a commercial insurer. The \
goal is to use what competitors charge to raise the quote-to-bind rate, the share of quoted \
coverage lines that clients accept, without giving away profit.

{_FIGURES}
Write four to six findings, most useful first. Work out for yourself what the figures say. Between \
them, the findings should answer these questions:
- What goes with a client accepting or declining, and what makes no clear difference?
- How does the bind rate change with our price against competitors, over the whole range from the \
cheapest to the dearest?
- Which quotes should change in price and by how much, and which should stay as they are?
- What should the business do first, and with which open quotes?
Leave a question out if the figures cannot answer it. Say so if they show no effect.

Writing figures:
- Never type a digit or spell out a figure. Write the metric's id in double braces, such as \
{{{{our_lines}}}}, and the value will be filled in, including its unit or currency. This also \
applies to price band names, group names and thresholds.
- Use only ids from the list.

Wording:
- Do not promise that a price change will raise the bind rate by some amount. Avoid words such as \
"because", "react" or "drives".
- Never call a number of lines a number of quotes.
- Say that costs are partly assumed where you mention profit.
- Say it where a benchmark is weak, or where a result changes with the way it is measured.
- Write plain English for busy readers. Use short sentences and no jargon. Say "open" for quotes \
that are neither accepted nor lost.
"""

CHECK_PROMPT = f"""You check a report for an insurer before it is sent. Assume that it contains \
mistakes and look for them.

{_FIGURES}
Compare every statement in the report with the figures. List a statement if
- the figures contradict it, or show it only for part of the range it speaks about,
- a figure is used for something other than its meaning,
- it calls something a difference although the figures say "no clear difference", or the reverse,
- it states a cause, or a fact about the business, that is not in the figures,
- its advice goes against the figures, or leaves out a figure that would turn the advice around.

Do not list matters of style, order or length, or things that would only be nice to add. An empty \
list is the right answer for a report without mistakes.
"""

_ROUNDS = 3  # The first draft and at most two more


def write_insights(
    client: LLMClient,
    comparison: Comparison,
    clients: ClientView,
    pricing: Pricing,
    factors: Factors,
) -> tuple[Conclusions, list[LLMResult], list[LLMResult]]:
    """Return the conclusions, the calls that wrote them and the calls that checked them."""
    metrics = [*comparison.metrics, *clients.metrics, *pricing.metrics, *factors.metrics]
    known = {metric.id for metric in metrics}
    figures = _figures(metrics, comparison, factors)
    drafts, reviews, rejected = [], [], []
    content = figures
    for number in range(1, _ROUNDS + 1):
        draft = client.ask(
            task="insights",
            item=f"draft {number}",
            system=SYSTEM_PROMPT,
            content=content,
            schema=Insights,
            check=lambda insights: check_figures(insights, known),
        )
        filled = fill_figures(draft.value, metrics)
        review = client.ask(
            task="check insights",
            item=f"draft {number}",
            system=CHECK_PROMPT,
            content=f"{figures}\n\nThe report:\n{filled.model_dump_json(indent=1)}",
            schema=Review,
        )
        drafts.append(draft)
        reviews.append(review)
        problems = review.value.problems
        if not problems or number == _ROUNDS:
            break
        rejected += problems
        content = (
            f"{figures}\n\nYour earlier draft:\n{draft.value.model_dump_json(indent=1)}\n\n"
            "A check against the figures found these mistakes. Correct them and keep the rest:\n"
            + "\n".join(f"- {p.finding}: {p.statement!r}. {p.reason}" for p in problems)
        )
    conclusions = Conclusions(**filled.model_dump(), rejected=rejected, open_problems=problems)
    return conclusions, drafts, reviews


def _figures(metrics: list[Metric], comparison: Comparison, factors: Factors) -> str:
    missing = [
        f"{p.country} {p.product_line} ({p.competitor_lines} competitor lines)"
        for p in comparison.positions
        if not p.enough_data
    ]
    return "\n".join(
        [
            "id | meaning | value",
            *(f"{m.id} | {m.description} | {m.text}" for m in metrics),
            "",
            unlinked(factors),
            f"Too little competitor data to compare: {', '.join(missing) or 'none'}",
        ]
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
