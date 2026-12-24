"""Compare ways to read the competitor documents.

    uv run python evaluation/compare_models.py scans     three ways to read the 29 scans
    uv run python evaluation/compare_models.py text      two models on the text documents
    uv run python evaluation/compare_models.py repeat    the cheap model three times on the scans

Scans are scored against scan_gold.json, which was typed in by an AI assistant from the pictures.
Text documents are scored against the fixed patterns in regex_check.py.
Every call is cached, so repeating a command is free.
"""

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from competesignal.config import load_settings
from competesignal.definitions.schema import ExtractionMethod
from competesignal.llm import LLMClient
from competesignal.reading.documents import Document, find_files, read_document
from competesignal.reading.extraction import SYSTEM_PROMPT, ExtractedDocument, extract_document
from competesignal.reading.regex_check import compare, read_with_patterns
from competesignal.reading.scans import ocr_pieces
from competesignal.tables.normalize import parse_amount, parse_date

HERE = Path(__file__).parent
SETTINGS = load_settings(HERE.parent / "config.toml")
ROOT = SETTINGS.paths.competitor_docs
OPUS, HAIKU = "anthropic/claude-opus-5-5", "anthropic/claude-haiku-5-5"


def client(model: str, run: int = 1) -> LLMClient:
    cache = SETTINGS.paths.cache_dir
    return LLMClient(
        model,
        SETTINGS.llm,
        cache if run == 1 else cache.with_name(f"{cache.name}-repeat-{run}"),
        SETTINGS.paths.output_dir / "evaluation_usage.jsonl",
    )


def ask_with_ocr(llm: LLMClient, document: Document):
    text = "\n".join(ocr_pieces(document.path))
    return llm.ask(
        task="extract-ocr",
        item=document.name,
        system=SYSTEM_PROMPT,
        content=f"<document>\n{text}\n</document>",
        schema=ExtractedDocument,
    )


def read_all(llm: LLMClient, documents: list[Document], ask) -> tuple[dict, str]:
    """The answers by document, and one line about tokens, cost and time."""
    seconds = []

    def timed(document: Document):
        start = time.monotonic()
        result = ask(llm, document)
        if not result.cached:
            seconds.append(time.monotonic() - start)
        return result

    results = {d.name: r for d, r in llm.ask_many(documents, timed)}
    failed = {name: r for name, r in results.items() if isinstance(r, Exception)}
    for name, error in failed.items():
        print(f"  FAILED {name}: {error}")
    good = {name: r for name, r in results.items() if name not in failed}
    cost = sum(r.full_cost_usd or 0 for r in good.values())
    speed = f"{statistics.median(seconds):.1f} s" if seconds else "not measured (cached)"
    summary = (
        f"{len(good)}/{len(documents)} documents, "
        f"{sum(r.input_tokens for r in good.values()):,} tokens in, "
        f"{sum(r.output_tokens for r in good.values()):,} out, ${cost:.4f}, "
        f"${cost / max(len(good), 1):.5f} each, median {speed}"
    )
    return {name: r.value for name, r in good.items()}, summary


def same(field: str, got: str, want: str) -> bool:
    if field in ("premium", "limit", "deductible"):
        return parse_amount(got) == parse_amount(want)
    if field == "effective_date":
        return parse_date(got) == parse_date(want)
    return " ".join(got.split()).casefold() == want.casefold()


def score_scans(answers: dict, gold: dict) -> tuple[int, int, Counter, list[str]]:
    right = total = 0
    wrong_by_kind, errors = Counter(), []
    for name, expected in gold.items():
        lines = answers[name].lines if name in answers else []
        if len(lines) != len(expected["lines"]):
            errors.append(f"{name}: {len(lines)} lines, expected {len(expected['lines'])}")
        for number, want in enumerate(expected["lines"]):
            for field, value in want.items():
                total += 1
                got = str(getattr(lines[number], field)) if number < len(lines) else ""
                if same(field, got, value):
                    right += 1
                else:
                    wrong_by_kind[expected["kind"], field] += 1
                    errors.append(f"{name} line {number + 1} {field}: {got!r}, expected {value!r}")
    return right, total, wrong_by_kind, errors


def report(label: str, answers: dict, gold: dict, summary: str) -> None:
    right, total, by_kind, errors = score_scans(answers, gold)
    print(f"\n{label}: {right}/{total} values right ({right / total:.1%})\n  {summary}")
    if by_kind:
        print("  wrong by kind:", ", ".join(f"{k} {f} {n}" for (k, f), n in by_kind.items()))
    for error in errors:
        print(f"  {error}")


def scans() -> tuple[list[Document], dict]:
    gold = json.loads((HERE / "scan_gold.json").read_text(encoding="utf-8"))
    documents = [read_document(ROOT, ROOT / name) for name in gold]
    print("kinds:", dict(Counter(item["kind"] for item in gold.values())))
    return documents, gold


def compare_scans() -> None:
    documents, gold = scans()
    for label, model, ask in (
        ("A  Opus 5.5 reads the picture", OPUS, extract_document),
        ("B  Haiku 5.5 reads the picture", HAIKU, extract_document),
        ("C  OCR, then Haiku 5.5 reads the text", HAIKU, ask_with_ocr),
    ):
        answers, summary = read_all(client(model), documents, ask)
        report(label, answers, gold, summary)


def compare_repeats() -> None:
    documents, gold = scans()
    runs = []
    for run in (1, 2, 3):
        answers, summary = read_all(client(HAIKU, run), documents, extract_document)
        report(f"Run {run}", answers, gold, summary)
        runs.append(answers)
    changed = [
        name for name in gold if len({r[name].model_dump_json() for r in runs if name in r}) > 1
    ]
    print(f"\n{len(changed)} documents with any difference between runs: {changed}")


def compare_text() -> None:
    documents = [read_document(ROOT, path) for path in find_files(ROOT)]
    documents = [d for d in documents if d.method is ExtractionMethod.TEXT]
    for label, model in (("Haiku 5.5", HAIKU),):
        answers, summary = read_all(client(model), documents, extract_document)
        checked = compared = 0
        differences = []
        for document in documents:
            expected = read_with_patterns(document.text)
            if expected is None or document.name not in answers:
                continue
            count, found = compare(answers[document.name], expected)
            checked, compared = checked + 1, compared + count
            differences += [f"{document.name}: {difference}" for difference in found]
        print(f"\n{label}: {summary}")
        print(f"  {checked} documents, {compared} values, {len(differences)} differences")
        for difference in differences[:60]:
            print(f"  {difference}")


if __name__ == "__main__":
    {"scans": compare_scans, "text": compare_text, "repeat": compare_repeats}[sys.argv[1]]()
