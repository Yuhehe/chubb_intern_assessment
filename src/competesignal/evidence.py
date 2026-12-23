"""Check that a value the LLM copied is really printed in the document."""

import re
import unicodedata

# OCR confuses a few letters and similar Chinese characters, so names need not match in full.
MIN_SHARE_OF_NAME = 0.75


class TextEvidence:
    """The document's own text, so everything must match exactly, apart from line wrapping."""

    def __init__(self, text: str):
        self._printed = _squash(text)

    def has_value(self, value: str) -> bool:
        return _contains(_squash(value), self._printed)

    has_name = has_value


class OcrEvidence:
    """Text read by OCR: numbers and dates must match exactly, names may differ slightly."""

    def __init__(self, pieces: list[str]):
        self._pieces = "|".join(_squash(piece) for piece in pieces)
        self._letters = _without_accents(self._pieces)

    def has_value(self, value: str) -> bool:
        # The currency may be in another column of a table, so look for the number alone.
        amount = re.fullmatch(r"\D*?(\d[\d,]*(?:\.\d+)?)", value.strip())
        return _contains(_squash(amount[1] if amount else value), self._pieces)

    def has_name(self, value: str) -> bool:
        # OCR often joins words and adds accents, so look for each word anywhere in the text.
        parts = _parts(_without_accents(value))
        found = sum(len(part) for part in parts if part in self._letters)
        return found >= MIN_SHARE_OF_NAME * sum(map(len, parts))


def _squash(text: str) -> str:
    """Drop spaces, line breaks and letter case, which change when text wraps."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()


def _contains(squashed: str, printed: str) -> bool:
    """A number must match as a whole: 5,000 is not printed just because 15,000 is."""
    before = r"(?<![\d.,])" if squashed[:1].isdigit() else ""
    after = r"(?!\d|[.,]\d)" if squashed[-1:].isdigit() else ""
    return re.search(before + re.escape(squashed) + after, printed) is not None


def _without_accents(text: str) -> str:
    letters = unicodedata.normalize("NFD", text)
    return "".join(letter for letter in letters if not unicodedata.combining(letter))


def _parts(text: str) -> list[str]:
    """Words, or single characters for Chinese."""
    normal = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+", normal)
