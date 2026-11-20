"""Extract the text layer of a PDF into a .txt file."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pymupdf


def extract_text(pdf_path: Path) -> str:
    """Extract the text layer of every page and lightly clean it."""
    with pymupdf.open(pdf_path) as document:
        pages = [page.get_text("text", sort=True) for page in document]
    return clean_text("\n\n".join(pages))


def clean_text(raw: str) -> str:
    """Normalize whitespace and rejoin words split across lines."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    text = re.sub(
        r"(\w)-\n(.)",
        lambda match: (
            match.group(1) + match.group(2)
            if match.group(2).islower()
            else match.group(0)
        ),
        text,
    )
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text from a PDF with PyMuPDF.")
    parser.add_argument("pdf", type=Path, help="PDF to read")
    parser.add_argument("--txt", type=Path, help="where to write the text (default: <pdf>.txt)")
    args = parser.parse_args()

    pdf_path = args.pdf.expanduser()
    if not pdf_path.is_file():
        raise SystemExit(f"PDF not found: {pdf_path}")

    txt_path = (args.txt or pdf_path.with_suffix(".txt")).expanduser()
    text = extract_text(pdf_path)
    if not text:
        raise SystemExit("No text found in this PDF. It may be scanned; run OCR first.")

    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {len(text):,} characters to {txt_path}")


if __name__ == "__main__":
    main()
