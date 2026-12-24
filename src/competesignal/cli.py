"""Command line: `competesignal run` runs everything, other commands run one step."""

import argparse
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from competesignal.config import Settings, load_settings
from competesignal.definitions.product_lines import ProductLine, definitions_prompt
from competesignal.definitions.schema import ExtractionMethod
from competesignal.llm import LLMError
from competesignal.pipeline import STEPS, compare_extraction, make_client
from competesignal.reading.documents import find_files, read_document
from competesignal.reading.scans import image_content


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
    client = make_client(settings, settings.llm.read_model)
    system = (
        "Read the insurance quotation. Copy text exactly as printed. "
        "If it holds several quotes, use the first one.\n"
        f"Choose the product line by what is covered:\n{definitions_prompt()}"
    )
    for path in samples:
        if path is None:
            print("Skipped: no sample of this kind")
            continue
        document = read_document(root, path)
        scanned = document.method is ExtractionMethod.VISION
        result = client.ask(
            task="check-llm",
            item=document.name,
            system=system,
            content=image_content(path) if scanned else document.text,
            schema=_QuickLook,
        )
        cost = "unknown" if result.cost_usd is None else f"${result.cost_usd:.4f}"
        print(f"\n{document.name}\n{result.value.model_dump_json(indent=2)}")
        print(
            f"{result.model}, {result.input_tokens} in / {result.output_tokens} out, "
            f"cost {cost}{' (from cache)' if result.cached else ''}"
        )


CHECKS = {"check-llm": check_llm, "compare-extraction": compare_extraction}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="competesignal", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    commands = parser.add_subparsers(dest="command", required=True)
    run_all = commands.add_parser("run", help="run every step in order")
    parsers = {
        name: commands.add_parser(name, help=step.__doc__.splitlines()[0])
        for name, step in {**STEPS, **CHECKS}.items()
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
        for name in STEPS if args.command == "run" else [args.command]:
            print(f"== {name}")
            if name == "extract":
                STEPS[name](settings, args.sample)
            else:
                STEPS[name](settings)
    except (FileNotFoundError, ValueError, LLMError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
