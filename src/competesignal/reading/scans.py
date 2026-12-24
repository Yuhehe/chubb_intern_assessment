"""Scanned documents: pictures for the vision model, and OCR as a second reader."""

import base64
import hashlib
import io
import mimetypes
from functools import cache
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

LONG_EDGE_PIXELS = 2000


def page_images(path: Path) -> list[tuple[str, bytes]]:
    """Every page as (media type, bytes)."""
    if path.suffix.lower() != ".pdf":
        media_type = mimetypes.guess_type(path.name)[0] or "image/png"
        return [(media_type, path.read_bytes())]
    images = []
    with pdfium.PdfDocument(path) as pdf:
        for page in pdf:
            picture = page.render(scale=LONG_EDGE_PIXELS / max(page.get_size())).to_pil()
            buffer = io.BytesIO()
            picture.convert("RGB").save(buffer, format="PNG")
            images.append(("image/png", buffer.getvalue()))
    return images


def image_content(path: Path) -> list[dict]:
    """The pages in the form an LLM request needs."""
    return [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{kind};base64,{base64.b64encode(data).decode()}"},
        }
        for kind, data in page_images(path)
    ]


def scan_id(path: Path) -> str:
    """The same on every computer. The pictures are not: PNG files can be packed in many ways."""
    return f"{hashlib.sha256(path.read_bytes()).hexdigest()}, {LONG_EDGE_PIXELS} pixels"


def ocr_pieces(path: Path) -> list[str]:
    """Every piece of text that OCR finds. Runs on this computer."""
    pieces = []
    for _, data in page_images(path):
        with Image.open(io.BytesIO(data)) as picture:
            pixels = np.array(picture.convert("RGB"))[:, :, ::-1]  # OCR expects BGR
        pieces += _engine()(pixels).txts or ()
    return pieces


@cache
def _engine():
    from rapidocr import RapidOCR  # Slow to import, and only needed when there are scans.

    return RapidOCR(params={"Global.log_level": "error"})
