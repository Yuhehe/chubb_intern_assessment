"""Command line: `competesignal run` runs everything, other commands run one step."""

import argparse
import base64
import mimetypes
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from competesignal.config import Settings, load_settings
from competesignal.documents import find_files, pick_sample, read_document
from competesignal.extraction import (
    Extraction,
    extract_text_document,
    find_problems,
    load_extractions,
    save_extractions,
)
from competesignal.llm import LLMClient, LLMError
from competesignal.master import baseline, definition_mismatches, load_master
from competesignal.product_lines import ProductLine, definitions_prompt
from competesignal.regex_check import compare, read_with_patterns
from competesignal.schema import ExtractionMethod


def run_baseline(settings: Settings, sample: int | None = None) -> None:
    """Our own bind rate and premium for each product line and country."""
    lines = load_master(settings.paths.master_data)
    mismatches = definition_mismatches(lines)
    if mismatches:
        print(f"Warning: description differs from our definition: {', '.join(mismatches)}")
    settings.paths.output_dir.mkdir(parents=True, exist_ok=True)
    for name, by in {
        "baseline_by_product": ["product_line"],
        "baseline_by_country_product": ["country", "product_line"],
    }.items():
        table = baseline(lines, by)
        path = settings.paths.output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"\n{table.round(3).to_string(index=False)}\nSaved to {path}")


def run_extract(settings: Settings, sample: int | None = None) -> None:
    """Read the competitor documents with the LLM."""
    root = settings.paths.competitor_docs
    documents, failures = [], []
    for path in find_files(root):
        try:
            documents.append(read_document(root, path))
        except Exception as error:  # noqa: BLE001 - an unreadable file must not stop the rest
            failures.append((path.relative_to(root).as_posix(), error))
    texts = [document for document in documents if document.method is ExtractionMethod.TEXT]
    scans = len(documents) - len(texts)
    if sample:
        texts = pick_sample(texts, sample)
    print(f"Reading {len(texts)} text documents. {scans} scans are not read yet.")

    client = _client(settings)
    extractions, cost, unpriced = [], 0.0, 0
    for document, result in client.ask_many(texts, lambda d: extract_text_document(client, d)):
        if isinstance(result, Exception):
            failures.append((document.name, result))
            continue
        cost += result.cost_usd or 0
        unpriced += result.cost_usd is None
        extractions.append(
            Extraction(
                source_file=document.name,
                method=document.method,
                model=result.model,
                answer=result.value,
                problems=find_problems(result.value, document.text),
            )
        )
    path = _extractions_path(settings)
    save_extractions(extractions, path)

    lines = sum(len(extraction.answer.lines) for extraction in extractions)
    print(f"{len(extractions)} documents read, {lines} coverage lines, cost ${cost:.4f}")
    if unpriced:
        print(f"Warning: no price known for {unpriced} answers, so the cost is too low")
    for extraction in extractions:
        for problem in extraction.problems:
            print(f"  Review {extraction.source_file}: {problem}")
    for name, error in failures:
        print(f"  FAILED {name}: {error}")
    print(f"Saved to {path}")
    if failures and not extractions:
        raise LLMError("no document could be read")


def compare_extraction(settings: Settings) -> None:
    """Compare the LLM's answers with an independent reading by fixed patterns."""
    path = _extractions_path(settings)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `competesignal extract` first.")
    root = settings.paths.competitor_docs
    documents = compared = 0
    differences = []
    for extraction in load_extractions(path):
        expected = read_with_patterns(read_document(root, root / extraction.source_file).text)
        if expected is None:
            continue
        count, found = compare(extraction.answer, expected)
        documents += 1
        compared += count
        differences += [f"{extraction.source_file}: {difference}" for difference in found]
    print(f"{documents} documents, {compared} values compared, {len(differences)} differences")
    for difference in differences:
        print(f"  {difference}")


def _extractions_path(settings: Settings) -> Path:
    return settings.paths.output_dir / "extractions.jsonl"


class _QuickLook(BaseModel):
    """The few fields used to check that the LLM connection works."""

    model_config = ConfigDict(extra="forbid")

    insurer: str
    product_text: str
    product_line: ProductLine
    premium_as_printed: str


def check_llm(settings: Settings) -> None:
    """Send one text document and one image to the model and print what it reads."""
    root = settings.paths.competitor_docs
    files = find_files(root)
    samples = [
        next((path for path in files if path.suffix.lower() in suffixes), None)
        for suffixes in ({".txt"}, {".png", ".jpg", ".jpeg"})
    ]
    client = _client(settings)
    system = (
        "Read the insurance quotation. Copy text exactly as printed. "
        "If it holds several quotes, use the first one.\n"
        f"Choose the product line by what is covered:\n{definitions_prompt()}"
    )
    for path in samples:
        if path is None:
            print("Skipped: no sample of this kind")
            continue
        name = str(path.relative_to(root))
        result = client.ask(
            task="check-llm", item=name, system=system, content=_content(path), schema=_QuickLook
        )
        cost = "unknown" if result.cost_usd is None else f"${result.cost_usd:.4f}"
        print(f"\n{name}\n{result.value.model_dump_json(indent=2)}")
        print(
            f"{result.model}, {result.input_tokens} in / {result.output_tokens} out, "
            f"cost {cost}{' (from cache)' if result.cached else ''}"
        )


def _content(path: Path) -> str | list[dict]:
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8")
    media_type = mimetypes.guess_type(path.name)[0]
    data = base64.b64encode(path.read_bytes()).decode()
    return [{"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}]


def _client(settings: Settings) -> LLMClient:
    return LLMClient(
        settings.llm, settings.paths.cache_dir, settings.paths.output_dir / "llm_usage.jsonl"
    )


# Steps of the full run, in order. Later stages add theirs here.
PIPELINE = {"baseline": run_baseline, "extract": run_extract}
CHECKS = {"check-llm": check_llm, "compare-extraction": compare_extraction}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="competesignal", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    run_all = commands.add_parser("run", help="run every step in order")
    parsers = {
        name: commands.add_parser(name, help=step.__doc__.splitlines()[0])
        for name, step in {**PIPELINE, **CHECKS}.items()
    }
    for sampled in (run_all, parsers["extract"]):
        sampled.add_argument(
            "--sample", type=int, metavar="N", help="read only N documents of mixed kinds"
        )
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.config)
        if args.command in CHECKS:
            CHECKS[args.command](settings)
            return 0
        names = PIPELINE if args.command == "run" else [args.command]
        for name in names:
            print(f"== {name}")
            PIPELINE[name](settings, getattr(args, "sample", None))
    except (FileNotFoundError, ValueError, LLMError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
