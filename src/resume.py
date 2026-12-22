"""Resume parsing utilities for PDF, DOCX, and TXT uploads."""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO

from src.analysis import extract_skills

SUPPORTED_RESUME_EXTENSIONS = (".pdf", ".docx", ".txt")


class ResumeParseError(RuntimeError):
    """Raised when a résumé cannot be parsed or contains no extractable text."""


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ResumeParseError(
            "PDF support requires `pypdf`. Install it with `pip install pypdf`."
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except Exception as exc:
        raise ResumeParseError(f"Could not read PDF file: {exc}") from exc

    text = "\n".join(p for p in pages if p).strip()
    if not text:
        raise ResumeParseError(
            "No selectable text found in this PDF. If it is a scanned image, "
            "upload a text-based PDF, DOCX, or TXT résumé."
        )
    return text


def _extract_docx_text(data: bytes) -> str:
    try:
        import docx
    except ImportError as exc:  # pragma: no cover
        raise ResumeParseError(
            "DOCX support requires `python-docx`. Install it with `pip install python-docx`."
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
        parts: list[str] = [p.text.strip() for p in document.paragraphs if p.text and p.text.strip()]
        # Also include text inside resume layout tables
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text and cell.text.strip())
                if row_text:
                    parts.append(row_text)
    except Exception as exc:
        raise ResumeParseError(f"Could not read DOCX file: {exc}") from exc

    text = "\n".join(parts).strip()
    if not text:
        raise ResumeParseError("The uploaded DOCX résumé appears to be empty.")
    return text


def _extract_txt_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = data.decode(encoding).strip()
            if text:
                return text
        except UnicodeDecodeError:
            continue
    raise ResumeParseError("The uploaded TXT résumé appears to be empty or uses an unsupported encoding.")


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Extract plain text from raw résumé bytes given its filename extension."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_RESUME_EXTENSIONS:
        raise ResumeParseError(
            f"Unsupported résumé format '{ext or 'unknown'}'. Please upload PDF, DOCX, or TXT."
        )
    if not data:
        raise ResumeParseError("The uploaded file is empty.")

    if ext == ".pdf":
        return _extract_pdf_text(data)
    if ext == ".docx":
        return _extract_docx_text(data)
    return _extract_txt_text(data)


def extract_text_from_upload(uploaded_file: BinaryIO) -> str:
    """Extract plain text from a Streamlit UploadedFile or file-like object."""
    filename = getattr(uploaded_file, "name", "resume.txt")
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    data = uploaded_file.read()
    if isinstance(data, str):
        data = data.encode("utf-8")
    return extract_text_from_bytes(filename, data)


def extract_resume_skills(text: str) -> list[str]:
    """Extract canonical skills from résumé text."""
    return extract_skills(text)


SAMPLE_RESUME_TEXT = """
ANANYA SHARMA — Data Analyst
Bengaluru, India | ananya.sharma@example.com | github.com/ananyasharma

SUMMARY
Detail-oriented Data Analyst with 2+ years of experience transforming raw business datasets
into actionable dashboards, executive KPIs, and automated reporting workflows.

TECHNICAL SKILLS
Programming & Databases: Python, SQL, PostgreSQL, Pandas, NumPy, Git
Analytics & BI: Excel (Pivot Tables, XLOOKUP), Power BI, Data Visualization, Statistics, A/B Testing
Tools & Collaboration: Stakeholder Management, Agile, REST API, Jupyter

EXPERIENCE
Data Analyst | FinEdge Analytics (2024 – Present)
- Built automated Python & SQL ETL pipelines reducing weekly reporting effort by 60%.
- Designed executive Power BI dashboards tracking retention, churn, and cohort revenue.
- Partnered with Product teams to evaluate checkout A/B testing experiments with statistical rigor.

Junior Business Analyst | RetailPulse (2023 – 2024)
- Automated monthly sales packs using Excel Power Query and SQL reporting views.
- Delivered ad-hoc business insights and data storytelling decks to regional directors.
""".strip()
