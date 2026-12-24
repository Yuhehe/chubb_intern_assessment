import csv
import json
import shutil

import pytest
from conftest import ROOT

from competesignal.cli import main
from competesignal.config import load_settings

QUICK_LOOK = (
    '{"insurer": "A", "product_text": "Fire", "product_line": "Property / Fire", '
    '"premium_as_printed": "HKD 1"}'
)


@pytest.fixture
def project(tmp_path):
    shutil.copy(ROOT / "config.toml", tmp_path)
    folder = tmp_path / "competitor_docs" / "hk" / "someone_new"
    folder.mkdir(parents=True)
    (folder / "quote.txt").write_text("Fire HKD 1", encoding="utf-8")
    (folder / "quote.png").write_bytes(b"not a real image")
    return tmp_path


def test_check_llm_sends_text_and_image(project, fake_claude, capsys):
    fake_claude.answer(QUICK_LOOK)
    assert main(["--config", str(project / "config.toml"), "check-llm"]) == 0
    kinds = {
        part["type"]
        for request in fake_claude.requests
        for part in request["messages"][0]["content"]
    }
    assert kinds == {"text", "image"}
    assert "someone_new/quote.png" in capsys.readouterr().out


def test_missing_documents_folder_is_explained(project, fake_claude, capsys):
    shutil.rmtree(project / "competitor_docs")
    assert main(["--config", str(project / "config.toml"), "check-llm"]) == 1
    assert "Competitor documents not found" in capsys.readouterr().err


def test_missing_workbook_is_explained(project, capsys):
    assert main(["--config", str(project / "config.toml"), "run"]) == 1
    assert "Master data workbook not found" in capsys.readouterr().err


def test_misspelt_setting_is_rejected(project):
    config = project / "config.toml"
    config.write_text(config.read_text().replace("max_tokens", "max_token"))
    with pytest.raises(ValueError, match="max_token"):
        load_settings(config)


EMPTY_ANSWER = (
    '{"doc_type": "single_quote", "policy_number": "", "previous_policy_number": "", '
    '"renewal_due_date": "", "tax_name": "", "tax_rate": "", "total_before_tax": "", '
    '"total_payable": "", "lines": []}'
)


def test_extract_reports_unreadable_files_and_empty_answers(project, fake_claude, capsys):
    (project / "competitor_docs" / "hk" / "broken.docx").write_bytes(b"not a Word file")
    fake_claude.answer(EMPTY_ANSWER)
    assert main(["--config", str(project / "config.toml"), "extract"]) == 0
    output = capsys.readouterr().out
    assert "FAILED hk/broken.docx" in output
    assert "FAILED hk/someone_new/quote.png: the answer could not be checked" in output
    saved = (project / "output" / "extractions.jsonl").read_text().splitlines()
    assert len(saved) == 1


def test_compare_needs_an_extraction_first(project, capsys):
    assert main(["--config", str(project / "config.toml"), "compare-extraction"]) == 1
    assert "Run the earlier steps first" in capsys.readouterr().err


def test_full_run_writes_a_page_with_filled_in_figures(project, fake_claude):
    line = {
        "insurer": "Someone New",
        "insured_name": "<b>Jade</b> Foods",
        "broker_name": "",
        "country": "HK",
        "industry_text": "cafe",
        "industry_label": "Food & Beverage Service",
        "product_text": "Fire",
        "product_line": "Property / Fire",
        "currency": "HKD",
        "premium": "HKD 19,500",
        "premium_tax": "not_stated",
        "limit": "HKD 5,000",
        "deductible": "HKD 100",
        "effective_date": "2026-10-01",
        "expiry_date": "",
    }
    finding = {"title": "T", "evidence": "{{our_lines}} lines", "action": "A", "limits": "L"}
    fake_claude.answer(json.dumps({**json.loads(EMPTY_ANSWER), "lines": [line]}))
    fake_claude.answer(json.dumps({"headline": "H 42", "findings": [finding]}))  # Typed a figure
    fake_claude.answer(json.dumps({"headline": "H", "findings": [finding]}))
    fake_claude.answer(json.dumps({"problems": []}))

    (project / "competitor_docs" / "hk" / "someone_new" / "quote.png").unlink()
    (project / "competitor_docs" / "hk" / "someone_new" / "quote.txt").write_text(
        " | ".join(str(value) for value in line.values()), encoding="utf-8"
    )
    workbook = next(ROOT.glob("*.xlsx"))
    shutil.copy(workbook, project)
    config = project / "config.toml"
    text = config.read_text().replace("min_competitor_lines = 5", "min_competitor_lines = 1")
    config.write_text(text)

    assert main(["--config", str(config), "run"]) == 0
    assert "An earlier answer was rejected" in json.dumps(fake_claude.requests[-2])
    page = (project / "output" / "report.html").read_text(encoding="utf-8")
    assert "34,010 lines" in page and "For a person to check" not in page
    assert "holds 1 to 5 coverage lines, and 38.1% of the lines are still open" in page
    assert "Someone New" in page and "<b>Jade" not in page
    # Quotes are re-priced against the one competitor there is.
    with (project / "output" / "price_advice.csv").open(encoding="utf-8") as file:
        advice = list(csv.DictReader(file))
    assert {(row["country"], row["product_line"]) for row in advice} == {("HK", "Property / Fire")}
    assert {float(row["competitor_benchmark"]) for row in advice} == {19500}


def test_a_doubtful_answer_is_read_again_by_the_larger_model(project, fake_claude, capsys):
    (project / "competitor_docs" / "hk" / "someone_new" / "quote.png").unlink()
    fake_claude.answer(EMPTY_ANSWER)
    assert main(["--config", str(project / "config.toml"), "extract"]) == 0
    assert [r["model"] for r in fake_claude.requests] == ["claude-haiku-5-5", "claude-opus-5-5"]
    assert "Read doubtful documents again: 1 calls" in capsys.readouterr().out
