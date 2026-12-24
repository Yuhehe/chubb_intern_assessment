import docx
import openpyxl
import pypdfium2 as pdfium
import pytest
from PIL import Image

from competesignal.definitions.schema import ExtractionMethod
from competesignal.reading.documents import find_files, pick_sample, read_document


def test_files_are_found_in_any_folder(tmp_path):
    deep = tmp_path / "sg" / "a_new_insurer" / "2027"
    deep.mkdir(parents=True)
    (deep / "quote.txt").write_text("x")
    (deep / ".DS_Store").write_text("x")
    assert [path.name for path in find_files(tmp_path)] == ["quote.txt"]


@pytest.mark.parametrize("make", [lambda p: None, lambda p: p.mkdir()])
def test_missing_or_empty_folder_is_explained(tmp_path, make):
    root = tmp_path / "docs"
    make(root)
    with pytest.raises(FileNotFoundError, match="ompetitor documents"):
        find_files(root)


def test_word_tables_keep_their_place(tmp_path):
    document = docx.Document()
    document.add_paragraph("before")
    table = document.add_table(rows=1, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1)).text = "merged"
    table.cell(0, 2).text = "AUD 100"
    document.add_paragraph("after")
    document.save(tmp_path / "a.docx")
    text = read_document(tmp_path, tmp_path / "a.docx").text
    assert text.splitlines() == ["before", "merged | AUD 100", "after"]


def test_excel_reads_every_sheet(tmp_path):
    workbook = openpyxl.Workbook()
    workbook.active.append(["Premium", 6900])
    workbook.create_sheet("Second").append(["Excess", None, 0])
    workbook.save(tmp_path / "a.xlsx")
    text = read_document(tmp_path, tmp_path / "a.xlsx").text
    assert "Premium | 6900" in text and "Excess |  | 0" in text


def test_pdf_with_only_a_picture_is_a_scan(tmp_path):
    Image.new("RGB", (200, 200), "white").save(tmp_path / "scan.pdf")
    assert read_document(tmp_path, tmp_path / "scan.pdf").method is ExtractionMethod.VISION


def test_images_are_scans_and_unknown_types_are_reported(tmp_path):
    (tmp_path / "a.JPG").write_bytes(b"x")
    (tmp_path / "a.msg").write_bytes(b"x")
    assert read_document(tmp_path, tmp_path / "a.JPG").method is ExtractionMethod.VISION
    with pytest.raises(ValueError, match="Unsupported file type: a.msg"):
        read_document(tmp_path, tmp_path / "a.msg")


def test_sample_is_mixed_and_repeatable(tmp_path):
    for name in ["hk/a.txt", "hk/b.txt", "hk/c.txt", "my/a.txt"]:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x")
    documents = [read_document(tmp_path, path) for path in find_files(tmp_path)]
    names = [document.name for document in pick_sample(documents, 2)]
    assert names == ["hk/a.txt", "my/a.txt"]
    assert len(pick_sample(documents, 99)) == 4


def test_pdf_without_any_text_goes_to_the_vision_model(tmp_path):
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    pdf.save(tmp_path / "blank.pdf")
    assert read_document(tmp_path, tmp_path / "blank.pdf").method is ExtractionMethod.VISION
