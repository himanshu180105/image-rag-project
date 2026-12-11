"""Step 1: Load PDFs or page images and extract text via Tesseract OCR."""

from dataclasses import dataclass
from pathlib import Path
import io
import numpy as np
import pymupdf
import pytesseract
from PIL import Image, ImageOps


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}


@dataclass
class ExtractedPage:
    """Extracted text and metadata for a single document page."""

    document: str
    page: int
    text_layer_chars: int
    image_count: int
    ocr_chars: int
    method: str
    raw_text: str


def _ocr_image(image: Image.Image) -> str:
    """Run Tesseract OCR on a PIL image, inverting dark-background pages if helpful."""
    gray = image.convert("L")
    raw_text = pytesseract.image_to_string(gray).strip()
    if float(np.mean(gray)) < 128.0:
        inv_text = pytesseract.image_to_string(ImageOps.invert(gray)).strip()
        if len(inv_text) > len(raw_text) and inv_text.count("\n") <= raw_text.count("\n") + 3:
            return inv_text
    return raw_text


def load_and_extract(input_path: str | Path, dpi: int = 300) -> list[ExtractedPage]:
    """Load a PDF or folder/single image and extract text using Tesseract OCR."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    pages: list[ExtractedPage] = []
    if path.suffix.lower() == ".pdf":
        doc = pymupdf.open(path)
        try:
            for page_idx, page in enumerate(doc, start=1):
                text_layer = page.get_text("text").strip()
                images = page.get_images(full=True)
                pix = page.get_pixmap(dpi=dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = _ocr_image(img)
                method = f"OCR (Tesseract, {dpi} dpi)"
                pages.append(
                    ExtractedPage(
                        document=path.name,
                        page=page_idx,
                        text_layer_chars=len(text_layer),
                        image_count=len(images),
                        ocr_chars=len(ocr_text),
                        method=method,
                        raw_text=ocr_text,
                    )
                )
        finally:
            doc.close()
        return pages

    image_files = (
        sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if path.is_dir()
        else [path]
    )
    for page_idx, img_path in enumerate(image_files, start=1):
        with Image.open(img_path) as img:
            ocr_text = _ocr_image(img)
        pages.append(
            ExtractedPage(
                document=img_path.name,
                page=page_idx,
                text_layer_chars=0,
                image_count=1,
                ocr_chars=len(ocr_text),
                method="OCR (Tesseract, image)",
                raw_text=ocr_text,
            )
        )
    return pages
