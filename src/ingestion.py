"""PDF ingestion, layout-aware Markdown extraction, and section-aware chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf4llm

from src.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS

HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
BOLD_SECTION_RE = re.compile(
    r"^\*\*(\d+(?:\.\d+)*\.?\s+[A-Z][^*\n]{2,80}|Abstract|Introduction|Related Work|Method(?:ology)?|Experiments?|Results?|Discussion|Conclusion|References|Bibliography)\*\*\s*$",
    re.IGNORECASE,
)
REFERENCE_SECTION_RE = re.compile(
    r"^(?:\d+\.?\s*)?(references|bibliography|works cited)\b",
    re.IGNORECASE,
)


@dataclass
class SectionData:
    section_index: int
    title: str
    page_start: int
    page_end: int
    content: str
    is_reference: bool = False


@dataclass
class ChunkData:
    chunk_index: int
    section_title: str
    page_start: int
    page_end: int
    text: str


@dataclass
class ParsedPaper:
    title: str
    page_count: int
    sections: list[SectionData] = field(default_factory=list)
    chunks: list[ChunkData] = field(default_factory=list)


def _clean_markdown(text: str) -> str:
    """Normalize whitespace and remove excessive blank lines."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_heading(line: str) -> str | None:
    """Return heading title if a line is a Markdown or bold section header."""
    stripped = line.strip()
    m = HEADING_RE.match(stripped)
    if m:
        return m.group(2).strip("* ").strip()
    m_bold = BOLD_SECTION_RE.match(stripped)
    if m_bold:
        return m_bold.group(1).strip()
    return None


def _split_text_into_chunks(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split section text into overlapping chunks preferring paragraph boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            start = 0
            while start < len(para):
                end = start + max_chars
                chunks.append(para[start:end].strip())
                if end >= len(para):
                    break
                start = max(0, end - overlap)
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else current
            current = f"{tail}\n\n{para}".strip()
            if len(current) > max_chars:
                current = para

    if current.strip():
        chunks.append(current.strip())

    return chunks


def parse_pdf(pdf_path: Path) -> ParsedPaper:
    """Parse an academic PDF into cleaned sections and retrieval-ready chunks."""
    pages_raw = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    if not isinstance(pages_raw, list) or not pages_raw:
        raise ValueError(f"Could not extract pages from PDF: {pdf_path.name}")

    page_count = len(pages_raw)
    sections: list[SectionData] = []
    current_title = "Header / Abstract"
    current_page_start = 1
    current_page_end = 1
    current_lines: list[str] = []
    in_references = False
    detected_paper_title: str | None = None

    def flush_section() -> None:
        nonlocal current_lines
        body = _clean_markdown("\n".join(current_lines))
        if body:
            sections.append(
                SectionData(
                    section_index=len(sections),
                    title=current_title,
                    page_start=current_page_start,
                    page_end=current_page_end,
                    content=body,
                    is_reference=bool(REFERENCE_SECTION_RE.match(current_title)),
                )
            )
        current_lines = []

    for idx, page_item in enumerate(pages_raw, start=1):
        page_num = int(page_item.get("metadata", {}).get("page", idx))
        page_text = _clean_markdown(page_item.get("text", ""))
        if not page_text:
            continue

        for line in page_text.splitlines():
            heading = _detect_heading(line)
            if heading:
                if detected_paper_title is None and page_num == 1 and len(heading) > 8:
                    detected_paper_title = heading
                if current_lines:
                    flush_section()
                current_title = heading
                current_page_start = page_num
                current_page_end = page_num
                if REFERENCE_SECTION_RE.match(heading):
                    in_references = True
                elif in_references and not heading.lower().startswith(("appendix", "acknowledg")):
                    in_references = False
                continue

            current_page_end = page_num
            current_lines.append(line)

    if current_lines:
        flush_section()

    if not sections:
        full_text = _clean_markdown("\n\n".join(p.get("text", "") for p in pages_raw))
        sections.append(
            SectionData(
                section_index=0,
                title="Full Document",
                page_start=1,
                page_end=page_count,
                content=full_text,
                is_reference=False,
            )
        )

    chunks: list[ChunkData] = []
    for sec in sections:
        if sec.is_reference:
            continue
        sec_chunks = _split_text_into_chunks(sec.content, CHUNK_SIZE_CHARS, CHUNK_OVERLAP_CHARS)
        for text in sec_chunks:
            chunks.append(
                ChunkData(
                    chunk_index=len(chunks),
                    section_title=sec.title,
                    page_start=sec.page_start,
                    page_end=sec.page_end,
                    text=text,
                )
            )

    paper_title = detected_paper_title or pdf_path.stem.replace("_", " ").replace("-", " ")
    return ParsedPaper(
        title=paper_title,
        page_count=page_count,
        sections=sections,
        chunks=chunks,
    )
