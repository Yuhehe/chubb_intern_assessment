"""An independent reading of the multi-section documents, used only to test the LLM.

These patterns fit the layouts in this data set. They are not part of the pipeline,
which has to work on layouts nobody has seen yet.
"""

import re

from competesignal.definitions.product_lines import OUR_PRODUCT_LINES
from competesignal.reading.extraction import ExtractedDocument

_SECTION = re.compile(r"^SECTION \d+ - (.+)$", re.MULTILINE)


def read_with_patterns(text: str) -> dict | None:
    """The values of a multi-section document, or None for any other kind of document."""
    head, *rest = _SECTION.split(text)
    if not rest:
        return None

    def find(pattern: str, where: str) -> str:
        match = re.search(pattern, where, re.MULTILINE)
        return match[1].strip() if match else ""

    period = re.search(r"^Period of Insurance: (\S+) to (\S+)", head, re.MULTILINE)
    lines = {}
    for heading, body in zip(rest[::2], rest[1::2], strict=True):
        product = next(p.value for p in OUR_PRODUCT_LINES if p.value.upper() == heading.strip())
        lines[product] = {
            "premium": find(r"^Premium: (.+)$", body),
            "limit": find(
                r"^\s*(?:Total|(?:Policy )?Limit of Liability:)\s+([A-Z]{3} [\d,]+)", body
            ),
            "deductible": find(r"^Excess: ([A-Z]{3} [\d,]+)", body),
        }
    return {
        "insurer": text.strip().splitlines()[0].strip(),
        "insured_name": find(r"^Insured: (.+)$", head),
        "broker_name": find(r"^Produced by: (.+)$", text),
        "effective_date": period[1] if period else "",
        "expiry_date": period[2] if period else "",
        "policy_number": find(r"^Policy No\.: (\S+)", head),
        "previous_policy_number": find(r"^Previous Policy No\.: (\S+)", head),
        "renewal_due_date": find(r"^Renewal Due Date: (\S+)", head),
        "tax_rate": find(r"^(?:GST|SST) \((\d+%)\)", text),
        "total_before_tax": find(r"^Total Base Premium: (.+)$", text),
        "total_payable": find(r"^Total Premium Due: (.+)$", text),
        "lines": lines,
    }


def compare(answer: ExtractedDocument, expected: dict) -> tuple[int, list[str]]:
    """How many values were compared, and a description of each difference."""
    compared, differences = 0, []

    def check(label: str, got: str, want: str) -> None:
        nonlocal compared
        compared += 1
        if _core(got) != _core(want):
            differences.append(f"{label}: LLM {got!r}, patterns {want!r}")

    for field in (
        "policy_number",
        "previous_policy_number",
        "renewal_due_date",
        "tax_rate",
        "total_before_tax",
        "total_payable",
    ):
        check(field, getattr(answer, field), expected[field])
    got_lines = {line.product_line.value: line for line in answer.lines}
    check("products", ", ".join(sorted(got_lines)), ", ".join(sorted(expected["lines"])))
    check("number of lines", str(len(answer.lines)), str(len(expected["lines"])))
    for product, values in expected["lines"].items():
        line = got_lines.get(product)
        if line is None:
            continue
        for field, want in values.items():
            check(f"{product} {field}", getattr(line, field), want)
        check(f"{product} currency", line.currency, values["premium"][:3])
        for field in ("insurer", "insured_name", "broker_name", "effective_date", "expiry_date"):
            check(f"{product} {field}", getattr(line, field), expected[field])
    return compared, differences


def _core(value: str) -> str:
    """Compare amounts by number only: 'AUD 1,000 Each Loss' equals '1,000'."""
    amount = re.match(r"^(?:[A-Z]{3} ?)?(\d[\d,]*)(?: |$)", value)
    return re.sub(r"\s+", " ", amount[1] if amount else value).strip().casefold()
