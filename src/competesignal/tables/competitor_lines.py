"""Build the common competitor records from what the LLM copied."""

import re
from collections import Counter, defaultdict

import pandas as pd

from competesignal.definitions.product_lines import ProductLine
from competesignal.definitions.schema import CheckStatus, CompetitorLine, TaxBasis
from competesignal.reading.extraction import ExtractedLine, Extraction, Problem
from competesignal.tables.normalize import parse_amount, parse_date, parse_percent

CURRENCY_OF = {"HK": "HKD", "MY": "MYR", "AU": "AUD"}
# A problem with any of these makes the price unsafe to compare.
PRICE_FIELDS = {"premium", "premium_net", "product_text", "product_line", "country", "currency"}


def build_lines(extractions: list[Extraction]) -> list[CompetitorLine]:
    lines = [
        _build_line(extraction, number, line)
        for extraction in extractions
        for number, line in enumerate(extraction.answer.lines, start=1)
    ]
    return _same_spelling(lines)


def _build_line(extraction: Extraction, number: int, line: ExtractedLine) -> CompetitorLine:
    answer = extraction.answer
    problems = [p for p in extraction.problems if p.line in (None, number)]

    def convert(field: str, printed: str, parse):
        value = parse(printed) if printed else None
        if printed and value is None:
            problems.append(Problem(line=number, field=field, message=f"unclear: {printed!r}"))
        return value

    premium = convert("premium", line.premium, parse_amount)
    if premium == 0:
        problems.append(Problem(line=number, field="premium", message="is zero"))
        premium = None
    if line.country and line.currency and CURRENCY_OF[line.country] != line.currency:
        message = f"{line.currency} does not belong to {line.country}"
        problems.append(Problem(line=number, field="currency", message=message))
    tax_rate = convert("tax_rate", answer.tax_rate, parse_percent)
    premium_net = _before_tax(premium, line.premium_tax, tax_rate)
    if premium is not None and premium_net is None:
        message = "includes tax, but the rate is not stated"
        problems.append(Problem(line=number, field="premium_net", message=message))

    return CompetitorLine(
        source_file=extraction.source_file,
        line_no=number,
        doc_type=answer.doc_type,
        extraction_method=extraction.method,
        model=extraction.model,
        insurer=_text(line.insurer),
        insured_name=_text(line.insured_name),
        broker_name=_text(line.broker_name),
        policy_number=_text(answer.policy_number),
        previous_policy_number=_text(answer.previous_policy_number),
        country=line.country or None,
        industry_text=_text(line.industry_text),
        industry_label=line.industry_label.value,
        product_text=_text(line.product_text),
        product_line=line.product_line,
        currency=line.currency or None,
        premium=premium,
        premium_net=premium_net,
        tax_basis=line.premium_tax,
        tax_name=_text(answer.tax_name),
        tax_rate_pct=tax_rate,
        limit=convert("limit", line.limit, parse_amount) or None,
        deductible=convert("deductible", line.deductible, parse_amount),
        effective_date=convert("effective_date", line.effective_date, parse_date),
        expiry_date=convert("expiry_date", line.expiry_date, parse_date),
        renewal_due_date=convert("renewal_due_date", answer.renewal_due_date, parse_date),
        raw_premium=_text(line.premium),
        raw_limit=_text(line.limit),
        raw_deductible=_text(line.deductible),
        raw_effective_date=_text(line.effective_date),
        raw_expiry_date=_text(line.expiry_date),
        raw_renewal_due_date=_text(answer.renewal_due_date),
        price_is_comparable=(
            premium_net is not None
            and bool(line.country)
            and line.product_line is not ProductLine.OTHER
            and not any(problem.field in PRICE_FIELDS for problem in problems)
        ),
        check_status=CheckStatus.NEEDS_REVIEW if problems else CheckStatus.PASSED,
        check_notes=[f"{problem.field}: {problem.message}" for problem in problems],
    )


def _before_tax(premium: float | None, basis: TaxBasis, rate_pct: float | None) -> float | None:
    """If the document does not mention tax, the premium is assumed to exclude it.

    Every document here that does state the basis quotes each cover before tax.
    """
    if premium is None or basis is not TaxBasis.INCLUSIVE:
        return premium
    return None if rate_pct is None else premium / (1 + rate_pct / 100)


def _text(value: str) -> str | None:
    return " ".join(value.split()) or None


def _same_spelling(lines: list[CompetitorLine]) -> list[CompetitorLine]:
    """Give one insurer one spelling: the most common one that differs only in case or marks."""

    def key(name: str) -> str:
        return re.sub(r"[\W_]+", "", name).casefold()

    spellings = defaultdict(Counter)
    for line in lines:
        if line.insurer:
            spellings[key(line.insurer)][line.insurer] += 1
    best = {
        # On a tie, prefer the spelling that is not all capitals.
        name: max(counts, key=lambda s: (counts[s], not s.isupper(), s))
        for name, counts in spellings.items()
    }
    return [
        line.model_copy(update={"insurer": best[key(line.insurer)]}) if line.insurer else line
        for line in lines
    ]


def to_table(lines: list[CompetitorLine]) -> pd.DataFrame:
    rows = [line.model_dump(mode="json") for line in lines]
    table = pd.DataFrame(rows, columns=list(CompetitorLine.model_fields))
    table["check_notes"] = table["check_notes"].map("; ".join)
    return table
