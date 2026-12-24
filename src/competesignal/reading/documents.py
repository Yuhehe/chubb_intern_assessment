"""Find competitor documents and read their text.

Documents are routed by what they contain, not by file extension: many PDFs are scans.
"""

from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

import docx
import openpyxl
import pypdfium2 as pdfium
from docx.table import Table

from competesignal.definitions.schema import ExtractionMethod

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
# Fewer characters than this on a page that holds a picture means the page is a scan.
MIN_PAGE_CHARACTERS = 20


@dataclass(frozen=True)
class Document:
    name: str  # Path below the documents folder, with forward slashes
    path: Path
    method: ExtractionMethod
    text: str = ""  # Empty for a scan


def find_files(root: Path) -> list[Path]:
    """Every file below `root`. Folder names are never relied on."""
    if not root.is_dir():
        raise FileNotFoundError(f"Competitor documents not found: {root}")
    files = [path for path in root.rglob("*") if path.is_file() and not path.name.startswith(".")]
    if not files:
        raise FileNotFoundError(f"No competitor documents in {root}")
    return sorted(files)


def read_document(root: Path, path: Path) -> Document:
    name = path.relative_to(root).as_posix()
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return Document(name, path, ExtractionMethod.VISION)
    readers = {".pdf": _read_pdf, ".docx": _read_docx, ".xlsx": _read_xlsx, ".txt": _read_txt}
    if suffix not in readers:
        raise ValueError(f"Unsupported file type: {name}")
    text = readers[suffix](path)
    if text is None or not text.strip():
        return Document(name, path, ExtractionMethod.VISION)
    return Document(name, path, ExtractionMethod.TEXT, text)


def pick_sample(documents: list[Document], size: int) -> list[Document]:
    """A repeatable sample that takes turns between scans, file types and top folders."""
    groups: dict[tuple[str, str, str], list[Document]] = {}
    for document in documents:
        key = (document.method, document.path.suffix.lower(), document.name.split("/")[0])
        groups.setdefault(key, []).append(document)
    turns = zip_longest(*groups.values())
    mixed = [document for turn in turns for document in turn if document is not None]
    return sorted(mixed[:size], key=lambda document: document.name)


def _read_pdf(path: Path) -> str | None:
    """The text of every page, or None if any page is a scan."""
    pages = []
    with pdfium.PdfDocument(path) as pdf:
        for page in pdf:
            text = page.get_textpage().get_text_bounded().replace("\r\n", "\n")
            if len(text.strip()) < MIN_PAGE_CHARACTERS:
                pictures = page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE], max_depth=5)
                if any(True for _ in pictures):
                    return None
            pages.append(text)
    return "\n".join(pages)


def _read_docx(path: Path) -> str:
    """Paragraphs and tables in reading order."""
    lines = []
    for block in docx.Document(str(path)).iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                cells = []
                previous = None
                for cell in row.cells:
                    if cell._tc is not previous:  # A merged cell is returned once per column.
                        cells.append(cell.text.strip())
                    previous = cell._tc
                lines.append(" | ".join(cells))
        else:
            lines.append(block.text)
    return "\n".join(lines)


def _read_xlsx(path: Path) -> str:
    workbook = openpyxl.load_workbook(path, data_only=True)
    lines = []
    for sheet in workbook.worksheets:
        lines.append(f"[Sheet: {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if value is None else str(value) for value in row]
            if any(cells):
                lines.append(" | ".join(cells))
    return "\n".join(lines)


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")
