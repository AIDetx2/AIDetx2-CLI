from pathlib import Path
from collections import Counter
import re

import typer
import fitz  # PyMuPDF
import docx2txt


# -----------------------------
# General cleaning
# -----------------------------

def clean_text(text: str) -> str:
    """
    Normalize extracted text.
    """

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Fix excessive spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Fix excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# -----------------------------
# Remove references
# -----------------------------

def remove_references(text: str) -> str:
    """
    Remove bibliography/reference sections.
    """

    patterns = [
        r"\nreferences\s*\n",
        r"\nbibliography\s*\n",
        r"\nworks cited\s*\n",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return text[:match.start()].strip()

    return text

def remove_front_matter(text: str) -> str:
    """
    Remove title, authors, affiliations, and metadata
    before the actual document starts.
    """

    patterns = [
        r"\nabstract\s*\n",
        r"\nintroduction\s*\n",
        r"\n1\.\s+introduction\s*\n",
        r"\n1\s+introduction\s*\n",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return text[match.end():].strip()

    return text

# -----------------------------
# Remove page numbers
# -----------------------------

def is_page_number(line: str) -> bool:

    patterns = [
        r"^\d+$",                  # 10
        r"^page\s+\d+$",           # Page 10
        r"^\d+\s*/\s*\d+$",        # 10/200
    ]

    return any(
        re.match(p, line, re.IGNORECASE)
        for p in patterns
    )


# -----------------------------
# PDF extraction
# -----------------------------

def extract_pdf(
    path: Path,
    remove_headers_footers=True,
) -> str:

    doc = fitz.open(path)

    pages = []

    for page in doc:

        height = page.rect.height

        blocks = page.get_text(
            "blocks"
        )

        # Reading order
        blocks.sort(
            key=lambda b: (
                b[1],
                b[0]
            )
        )

        page_lines = []

        for block in blocks:

            x0, y0, x1, y1, text, *_ = block

            text = text.strip()

            if not text:
                continue


            if remove_headers_footers:

                # top 5%
                if y0 < height * 0.05:
                    continue

                # bottom 5%
                if y1 > height * 0.95:
                    continue


            for line in text.splitlines():

                line = line.strip()

                if not line:
                    continue

                if is_page_number(line):
                    continue

                page_lines.append(line)


        pages.append(
            "\n".join(page_lines)
        )


    text = "\n\n".join(pages)

    return clean_text(text)


# -----------------------------
# DOCX extraction
# -----------------------------

def extract_docx(path: Path) -> str:

    text = docx2txt.process(
        str(path)
    )

    return clean_text(text)


# -----------------------------
# TXT extraction
# -----------------------------

def extract_txt(path: Path) -> str:

    text = path.read_text(
        encoding="utf-8",
        errors="ignore"
    )

    return clean_text(text)


# -----------------------------
# Main loader
# -----------------------------

def load_text(
    path: Path,
    remove_refs: bool = True,
    remove_metadata: bool =True,
) -> str:


    suffix = path.suffix.lower()


    if suffix == ".txt":

        text = extract_txt(path)


    elif suffix == ".pdf":

        text = extract_pdf(path)


    elif suffix == ".docx":

        text = extract_docx(path)


    else:

        raise typer.BadParameter(
            f"Unsupported file type: {suffix}"
        )

    if remove_metadata:
        text = remove_front_matter(text)

    if remove_refs:

        text = remove_references(text)


    return clean_text(text)