"""The steps of the pipeline. Each one reads files and writes files, so it can run on its own."""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from competesignal.analysis.clients import ClientView, study_clients
from competesignal.analysis.comparison import Comparison, compare
from competesignal.analysis.factors import Factors, study_factors
from competesignal.analysis.pricing import Pricing, study_prices
from competesignal.config import Settings
from competesignal.llm import LLMClient, LLMError, LLMResult
from competesignal.reading.documents import Document, find_files, pick_sample, read_document
from competesignal.reading.extraction import (
    Extraction,
    evidence_for,
    extract_document,
    find_problems,
    load_extractions,
    save_extractions,
)
from competesignal.reading.regex_check import compare as compare_with_patterns
from competesignal.reading.regex_check import read_with_patterns
from competesignal.reporting.insights import Conclusions, write_insights
from competesignal.reporting.report import ReadingSummary, StepCost, write_report
from competesignal.tables.competitor_lines import build_lines, to_table
from competesignal.tables.master import (
    baseline,
    definition_mismatches,
    load_fields,
    load_master,
    unknown_industries,
)

EXTRACTIONS = "extractions.jsonl"
READING = "reading.json"
COMPETITOR_LINES = "competitor_lines.csv"
COMPARISON = "comparison.json"
REVIEW_LIST = "review_list.csv"
CLIENTS = "clients.json"
CLIENT_MATCHES = "client_matches.csv"
PRICING = "pricing.json"
PRICE_ADVICE = "price_advice.csv"
FACTORS = "factors.json"
INSIGHTS = "insights.json"
INSIGHTS_COST = "insights_cost.json"
REPORT = "report.html"


def run_baseline(settings: Settings) -> None:
    """Our own bind rate and premium for each product line and country."""
    ours = load_master(settings.paths.master_data)
    mismatches = definition_mismatches(ours)
    if mismatches:
        print(f"Warning: description differs from our definition: {', '.join(mismatches)}")
    if unknown_industries(ours):
        print(f"Warning: industries not known to the LLM: {', '.join(unknown_industries(ours))}")
    for name, by in {
        "baseline_by_product.csv": ["product_line"],
        "baseline_by_country_product.csv": ["country", "product_line"],
    }.items():
        table = baseline(ours, by)
        table.to_csv(_output(settings, name), index=False)
        print(f"{table.round(3).to_string(index=False)}\n")


def run_extract(settings: Settings, sample: int | None = None) -> None:
    """Read the competitor documents with the LLM."""
    root = settings.paths.competitor_docs
    documents, failures = [], []
    files = find_files(root)
    for path in files:
        try:
            documents.append(read_document(root, path))
        except Exception as error:  # noqa: BLE001 - an unreadable file must not stop the rest
            failures.append(f"{path.relative_to(root).as_posix()}: {error}")
    if sample:
        documents = pick_sample(documents, sample)
    print(f"Reading {len(documents)} of {len(files)} documents")

    first = _read(make_client(settings, settings.llm.read_model), documents)
    doubtful = [d for d in documents if first[d.name].needs_second_look]
    second = {}
    if doubtful:
        print(f"{len(doubtful)} answers failed a check, reading them again with the larger model")
        second = _read(make_client(settings, settings.llm.reread_model), doubtful)

    extractions = []
    for document in documents:
        attempts = [a[document.name] for a in (second, first) if document.name in a]
        usable = [attempt.extraction for attempt in attempts if attempt.extraction]
        if usable:  # On a tie, min() keeps the larger model's answer, which comes first.
            extractions.append(min(usable, key=lambda extraction: len(extraction.problems)))
        else:
            failures.append(f"{document.name}: {attempts[0].error}")
    for failure in failures:
        print(f"  FAILED {failure}")
    if not extractions:
        raise LLMError("no document could be read")
    save_extractions(extractions, _output(settings, EXTRACTIONS))
    summary = ReadingSummary(
        found=len(files),
        selected=len(documents),
        read=len(extractions),
        reread=len(doubtful),
        failures=failures,
        costs=[
            _step_cost(step, results)
            for step, attempts in (
                ("Read documents", first),
                ("Read doubtful documents again", second),
            )
            if (results := [a.result for a in attempts.values() if a.result])
        ],
    )
    _output(settings, READING).write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    lines = sum(len(extraction.answer.lines) for extraction in extractions)
    print(f"{len(extractions)} documents read, {lines} coverage lines")
    for cost in summary.costs:
        print(f"  {cost.step}: {cost.calls} calls, {_price(cost)}")


@dataclass
class _Attempt:
    """One model's reading of one document."""

    result: LLMResult | None = None
    extraction: Extraction | None = None
    error: str = ""

    @property
    def needs_second_look(self) -> bool:
        return self.extraction is None or bool(self.extraction.problems)


def _read(client: LLMClient, documents: list[Document]) -> dict[str, _Attempt]:
    attempts = {}
    for document, result in client.ask_many(documents, lambda d: extract_document(client, d)):
        if isinstance(result, Exception):
            attempts[document.name] = _Attempt(error=str(result))
            continue
        try:
            evidence = evidence_for(document)
        except Exception as error:  # noqa: BLE001 - for example a damaged image
            message = f"the answer could not be checked: {error}"
            attempts[document.name] = _Attempt(result=result, error=message)
            continue
        extraction = Extraction(
            source_file=document.name,
            method=document.method,
            model=result.model,
            answer=result.value,
            problems=find_problems(result.value, evidence),
        )
        attempts[document.name] = _Attempt(result=result, extraction=extraction)
    return attempts


def run_normalize(settings: Settings) -> None:
    """Turn what was read into one table of competitor coverage lines."""
    lines = build_lines(load_extractions(_input(settings, EXTRACTIONS)))
    table = to_table(lines)
    table.to_csv(_output(settings, COMPETITOR_LINES), index=False)
    review = table[table["check_status"] == "needs_review"]
    comparable = int(table["price_is_comparable"].sum())
    print(f"{len(table)} lines, {comparable} with a comparable price, {len(review)} to review")
    for row in review.itertuples():
        print(f"  Review {row.source_file} line {row.line_no}: {row.check_notes}")


def run_compare(settings: Settings) -> None:
    """Compare our premiums with the competitors' and list the open quotes that are dearer."""
    ours = load_master(settings.paths.master_data)
    competitors = pd.read_csv(_input(settings, COMPETITOR_LINES))
    comparison, review = compare(ours, competitors, settings.comparison)
    if not comparison.compared_lines:
        raise ValueError(
            "no country and product line has enough competitor lines to compare. "
            "Read more documents, or lower min_competitor_lines in config.toml."
        )
    _output(settings, COMPARISON).write_text(comparison.model_dump_json(indent=1), encoding="utf-8")
    review.to_csv(_output(settings, REVIEW_LIST), index=False)
    enough = sum(position.enough_data for position in comparison.positions)
    print(
        f"{enough} of {len(comparison.positions)} country and product groups have enough data, "
        f"covering {comparison.compared_lines:,} of our {comparison.our_lines:,} lines"
    )
    for band in comparison.bands:
        rate = "too few" if band.bind_rate is None else f"{band.bind_rate:.1%}"
        print(f"  {band.label:<34} {band.lines:>6,} lines, bind rate {rate}")
    print(f"{len(review):,} open lines on the review list")
    test = comparison.benchmark
    if test and test.unseen is not None:
        print(
            f"Typical benchmark error: {test.unseen:.1%} on documents left out, "
            f"{test.seen:.1%} on documents seen, {test.unseen_without_industry:.1%} without "
            f"industry, {test.unseen_shuffled_industries:.1%} with industries shuffled"
        )
    print("The bind rate, counted in other ways:")
    for view in comparison.bind_rates:
        rate = "by country only" if view.rate is None else f"{view.rate:.1%}"
        print(f"  {view.name:<56} {rate}")


def run_clients(settings: Settings) -> None:
    """Match clients by name and compare the quotes they accepted with those they declined."""
    ours = load_master(settings.paths.master_data)
    competitors = pd.read_csv(_input(settings, COMPETITOR_LINES))
    view, matches = study_clients(ours, competitors, settings.comparison)
    _output(settings, CLIENTS).write_text(view.model_dump_json(indent=1), encoding="utf-8")
    matches.to_csv(_output(settings, CLIENT_MATCHES), index=False)
    print("Same client and product: how often the accepted quote was the one with")
    for term in view.terms:
        print(
            f"  {term.name:<38} {term.share:.1%}{'' if term.matters else '  no clear difference'}"
        )
    print(
        f"{view.matched_lines:,} of our lines have a competitor price for the same client, "
        f"from {view.matched_documents} documents"
    )


def run_pricing(settings: Settings) -> None:
    """Find the price against competitors with the best profit, and the open quotes above it."""
    ours = load_master(settings.paths.master_data)
    competitors = pd.read_csv(_input(settings, COMPETITOR_LINES))
    view, advice = study_prices(ours, competitors, settings.comparison, settings.pricing)
    if view is None:
        raise ValueError(
            "too few bound and lapsed lines with a competitor benchmark to see how price and bind "
            "rate relate"
        )
    _output(settings, PRICING).write_text(view.model_dump_json(indent=1), encoding="utf-8")
    advice.to_csv(_output(settings, PRICE_ADVICE), index=False)
    print("Bind rate by price against competitors, bound and lapsed lines")
    for step in view.steps:
        print(f"  {step.label:<24} {step.lines:>6,} lines, bind rate {step.bind_rate:.1%}")
    print(
        f"Target price: {view.target:+.0%} against competitors "
        f"({view.target_low:+.0%} to {view.target_high:+.0%}), "
        f"at least {view.share_of_best:.0%} of the best profit. "
        f"No change needed from {view.range_low:+.0%} to {view.range_high:+.0%} "
        f"(top end between {view.range_high_between[0]:+.0%} and {view.range_high_between[1]:+.0%})"
    )
    for fold in view.folds:
        print(
            f"  Without a fifth of the clients: target {fold.target:+.0%}, "
            f"range {fold.range_low:+.0%} to {fold.range_high:+.0%}, "
            f"{fold.share_of_best:.1%} of the best profit for the clients left out"
        )
    for country in view.countries:
        print(
            f"  {country.name} alone: target {country.target:+.0%}. The target for all gives "
            f"{country.share_of_best:.1%} of the best profit there"
        )
    for cut in view.cuts:
        print(
            f"  {cut.label:<24} cut {cut.suggested:.1%} ({cut.least:.1%} to {cut.most:.1%}), "
            f"bind rate {cut.bind_now:.0%} to {cut.bind_after:.0%}, "
            f"{cut.open_lines} valid open lines"
        )
    for pair in view.pairs:
        print(f"  {pair.name}: the cheaper one was accepted {pair.share:.1%} of the time")
    print(
        f"{view.advice_lines} valid open lines with a suggested premium, "
        f"{view.advice_above_usual} of them also above our own usual premium, "
        f"{view.claims_first} need a look at past claims first, "
        f"{view.close_calls} are close to the range"
    )


def run_factors(settings: Settings) -> None:
    """Test every field of the workbook for a link with acceptance and with our premium."""
    view = study_factors(load_fields(settings.paths.master_data), settings.comparison)
    _output(settings, FACTORS).write_text(view.model_dump_json(indent=1), encoding="utf-8")
    print(f"{len(view.tested)} fields tested on {view.lines:,} bound and lapsed lines")
    for title, links in (("acceptance", view.acceptance), ("our premium", view.premium)):
        print(f"Linked with {title}, all else equal: {'' if links else 'none'}")
        for link in links:
            print(f"  {link.field}: {link.highest} {link.high:.1%}, {link.lowest} {link.low:.1%}")
    print(
        "Accepted line ranked above a lapsed one, for new clients: "
        f"price only {view.ranking_price.new:.1%}, "
        f"with the linked fields {view.ranking_found.new:.1%}, "
        f"boosted trees with every field {view.ranking_all.new:.1%}"
    )
    print(
        f"{view.folds_with_same_fields} of {len(view.fold_fields)} searches without a fifth of the "
        f"clients found the same fields. False alarms: {view.false_alarms:.1%} of made-up outcomes"
    )


def run_insights(settings: Settings) -> None:
    """Let the LLM write conclusions from the figures, and check them."""
    comparison = _load(settings, COMPARISON, Comparison)
    clients = _load(settings, CLIENTS, ClientView)
    pricing = _load(settings, PRICING, Pricing)
    factors = _load(settings, FACTORS, Factors)
    client = make_client(settings, settings.llm.write_model)
    conclusions, drafts, reviews = write_insights(client, comparison, clients, pricing, factors)
    _output(settings, INSIGHTS).write_text(conclusions.model_dump_json(indent=2), encoding="utf-8")
    costs = [_step_cost("Write conclusions", drafts), _step_cost("Check conclusions", reviews)]
    _output(settings, INSIGHTS_COST).write_text(
        json.dumps([cost.model_dump() for cost in costs], indent=2), encoding="utf-8"
    )
    print(f"{conclusions.headline}\n{len(conclusions.findings)} findings, {len(drafts)} drafts")
    for cost in costs:
        print(f"{cost.step}: {_price(cost)}")
    for problem in conclusions.rejected:
        print(f"  Corrected: {problem.statement} ({problem.reason})")
    for problem in conclusions.open_problems:
        print(f"  For a person to check: {problem.statement} ({problem.reason})")


def run_report(settings: Settings) -> None:
    """Write the web page with conclusions, charts and tables."""
    reading = _load(settings, READING, ReadingSummary)
    costs = json.loads(_input(settings, INSIGHTS_COST).read_text(encoding="utf-8"))
    path = _output(settings, REPORT)
    write_report(
        path,
        insights=_load(settings, INSIGHTS, Conclusions),
        comparison=_load(settings, COMPARISON, Comparison),
        clients=_load(settings, CLIENTS, ClientView),
        pricing=_load(settings, PRICING, Pricing),
        factors=_load(settings, FACTORS, Factors),
        advice=pd.read_csv(_input(settings, PRICE_ADVICE)),
        review=pd.read_csv(_input(settings, REVIEW_LIST)),
        competitors=pd.read_csv(_input(settings, COMPETITOR_LINES)),
        reading=reading,
        costs=[*reading.costs, *(StepCost(**cost) for cost in costs)],
        review_above=settings.comparison.review_above,
    )
    print(f"Open {path}")


def compare_extraction(settings: Settings) -> None:
    """Compare the LLM's answers with an independent reading by fixed patterns."""
    root = settings.paths.competitor_docs
    documents = compared = 0
    differences = []
    for extraction in load_extractions(_input(settings, EXTRACTIONS)):
        expected = read_with_patterns(read_document(root, root / extraction.source_file).text)
        if expected is None:
            continue
        count, found = compare_with_patterns(extraction.answer, expected)
        documents += 1
        compared += count
        differences += [f"{extraction.source_file}: {difference}" for difference in found]
    print(f"{documents} documents, {compared} values compared, {len(differences)} differences")
    for difference in differences:
        print(f"  {difference}")


# The full run, in order. The name is also the command that runs the step alone.
STEPS = {
    "baseline": run_baseline,
    "extract": run_extract,
    "normalize": run_normalize,
    "compare": run_compare,
    "clients": run_clients,
    "pricing": run_pricing,
    "factors": run_factors,
    "insights": run_insights,
    "report": run_report,
}


def make_client(settings: Settings, model: str) -> LLMClient:
    log = _output(settings, "llm_usage.jsonl")
    return LLMClient(model, settings.llm, settings.paths.cache_dir, log)


def _output(settings: Settings, name: str) -> Path:
    settings.paths.output_dir.mkdir(parents=True, exist_ok=True)
    return settings.paths.output_dir / name


def _input(settings: Settings, name: str) -> Path:
    path = settings.paths.output_dir / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run the earlier steps first.")
    return path


def _load(settings: Settings, name: str, schema):
    return schema.model_validate_json(_input(settings, name).read_text(encoding="utf-8"))


def _step_cost(step: str, results: list[LLMResult]) -> StepCost:
    return StepCost(
        step=step,
        model=results[0].model,
        calls=len(results),
        input_tokens=sum(result.input_tokens for result in results),
        output_tokens=sum(result.output_tokens for result in results),
        cost_usd=sum(result.cost_usd or 0 for result in results),
        full_cost_usd=sum(result.full_cost_usd or 0 for result in results),
        unpriced_calls=sum(result.full_cost_usd is None for result in results),
    )


def _price(cost: StepCost) -> str:
    text = f"cost ${cost.cost_usd:.4f} (${cost.full_cost_usd:.4f} without cache)"
    if cost.unpriced_calls:
        text += f", not counting {cost.unpriced_calls} calls with no known price"
    return text
