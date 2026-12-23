"""Turn printed amounts and dates into numbers and dates. No LLM is involved."""

import re
import unicodedata
from datetime import date, datetime

_AMOUNT = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %b %Y", "%d %B %Y")


def parse_amount(printed: str) -> float | None:
    """The one number in the text, or None if there is not exactly one."""
    text = unicodedata.normalize("NFKC", printed)
    numbers = _AMOUNT.findall(text)
    if len(numbers) != 1:
        return None
    # "1.5 million" and "20k" would lose their unit, and "1.500" may mean 1,500.
    # Leave these to a person instead of returning a wrong number.
    rest = text.replace(numbers[0], " ", 1)
    if re.search(r"\b(?:k|m|mn|mil|million|thousand)\b|[萬万千億]", rest, re.IGNORECASE):
        return None
    if re.search(r"\.\d{3}$", numbers[0]):
        return None
    return float(numbers[0].replace(",", ""))


def parse_date(printed: str) -> date | None:
    """All three markets write the day before the month, so 01/10/2026 is 1 October."""
    text = " ".join(unicodedata.normalize("NFKC", printed).split())
    chinese = re.fullmatch(r"(\d{4})年(\d{1,2})月(\d{1,2})日", text.replace(" ", ""))
    if chinese:
        text = "-".join(chinese.groups())
    for date_format in _DATE_FORMATS:
        try:
            return datetime.strptime(text, date_format).date()
        except ValueError:
            continue
    return None


def parse_percent(printed: str) -> float | None:
    match = re.search(r"\d+(?:\.\d+)?(?=\s*%)", printed)
    return float(match[0]) if match else None
