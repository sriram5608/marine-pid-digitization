"""
PDF to Image Converter
======================
Converts each page of a PDF to a high-resolution PNG image.
Uses pdf2image library (poppler backend).

Usage:
    from src.preprocessing.pdf_converter import convert_pdf_to_images
    paths = convert_pdf_to_images("drawing.pdf", "data/processed", dpi=300)

Input: PDF file path
Output: List of PNG file paths (one per page)
"""
import os
from pathlib import Path
from pdf2image import convert_from_path
from typing import Optional


def convert_pdf_to_images(
    pdf_path: str,
    output_dir: str,
    dpi: int = 300,
    fmt: str = "png",
    first_page: Optional[int] = None,
    last_page: Optional[int] = None,
) -> list[str]:
    """
    Convert PDF pages to high-resolution images.

    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save output images
        dpi: Resolution. 300 = standard, 400-600 = for tiny symbols/text
        fmt: Output format ('png' recommended for lossless)
        first_page: Optional first page to convert (1-indexed)
        last_page: Optional last page to convert (1-indexed)

    Returns:
        List of output image file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(pdf_path).stem

    kwargs = {"dpi": dpi, "fmt": fmt}
    if first_page is not None:
        kwargs["first_page"] = first_page
    if last_page is not None:
        kwargs["last_page"] = last_page

    images = convert_from_path(pdf_path, **kwargs)

    output_paths = []
    for i, img in enumerate(images):
        page_num = (first_page or 1) + i
        out_path = os.path.join(output_dir, f"{stem}_page_{page_num}.{fmt}")
        img.save(out_path)
        output_paths.append(out_path)
        print(f"  Saved page {page_num}: {out_path}")

    return output_paths


def get_pdf_page_count(pdf_path: str) -> int:
    """Get the number of pages in a PDF without converting."""
    from pdf2image import pdfinfo_from_path
    info = pdfinfo_from_path(pdf_path)
    return info["Pages"]


def is_pdf(file_path: str) -> bool:
    """Check if file is a PDF by extension."""
    return Path(file_path).suffix.lower() == ".pdf"
