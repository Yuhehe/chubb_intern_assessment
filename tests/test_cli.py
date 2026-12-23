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
    assert "Review hk/someone_new/quote.txt: no coverage lines found" in output
    assert "1 scans are not read yet" in output
    saved = (project / "output" / "extractions.jsonl").read_text().splitlines()
    assert len(saved) == 1


def test_compare_needs_an_extraction_first(project, capsys):
    assert main(["--config", str(project / "config.toml"), "compare-extraction"]) == 1
    assert "Run `competesignal extract` first" in capsys.readouterr().err
