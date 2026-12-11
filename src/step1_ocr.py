"""Step 1: Load & Extract (OCR) from scanned PDF or page images while preserving page numbers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf
from PIL import Image
import pytesseract


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


@dataclass
class PageOCRRecord:
    page_number: int
    raw_text: str
    width: int
    height: int
    source: str

    @property
    def char_count(self) -> int:
        return len(self.raw_text)


def load_and_extract_ocr(input_path: Path, dpi: int = 200, lang: str = "eng") -> List[PageOCRRecord]:
    """Extract text via Tesseract OCR from a scanned PDF or a directory of page images."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    records: List[PageOCRRecord] = []

    if input_path.is_dir():
        image_files = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        if not image_files:
            raise ValueError(f"No supported page images found in {input_path}")

        for page_num, img_path in enumerate(image_files, start=1):
            with Image.open(img_path) as img:
                rgb_img = img.convert("RGB")
                raw_text = pytesseract.image_to_string(rgb_img, lang=lang)
                records.append(
                    PageOCRRecord(
                        page_number=page_num,
                        raw_text=raw_text,
                        width=rgb_img.width,
                        height=rgb_img.height,
                        source=img_path.name,
                    )
                )
        return records

    if input_path.suffix.lower() == ".pdf":
        doc = pymupdf.open(str(input_path))
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        try:
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                raw_text = pytesseract.image_to_string(img, lang=lang)
                records.append(
                    PageOCRRecord(
                        page_number=idx,
                        raw_text=raw_text,
                        width=pix.width,
                        height=pix.height,
                        source=f"{input_path.name}#page={idx}",
                    )
                )
        finally:
            doc.close()
        return records

    if input_path.suffix.lower() in SUPPORTED_IMAGE_EXTS:
        with Image.open(input_path) as img:
            rgb_img = img.convert("RGB")
            raw_text = pytesseract.image_to_string(rgb_img, lang=lang)
            return [
                PageOCRRecord(
                    page_number=1,
                    raw_text=raw_text,
                    width=rgb_img.width,
                    height=rgb_img.height,
                    source=input_path.name,
                )
            ]

    raise ValueError(f"Unsupported input format: {input_path}")
