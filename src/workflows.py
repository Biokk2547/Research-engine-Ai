"""Core AI workflows for reading research papers with Qwen3.5-0.8B."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from src.config import TOP_K_RETRIEVAL, UPLOAD_DIR, ensure_directories
from src.ingestion import parse_pdf
from src.llm import chat, chat_structured
from src.storage import get_sections, hybrid_search, save_paper, save_paper_card


class PaperCard(BaseModel):
    problem_statement: str = Field(description="Main research problem or motivation in 2-3 concise sentences.")
    proposed_method: str = Field(description="Core method, architecture, or approach proposed in the paper.")
    datasets_and_setup: str = Field(description="Datasets, benchmarks, or experimental setup used.")
    key_results: str = Field(description="Main quantitative or qualitative findings and metrics.")
    limitations: str = Field(description="Limitations or future work mentioned, or 'Not explicitly stated'.")
    thai_summary: str = Field(description="Short, clear summary of the paper in Thai (3-5 sentences).")


def ingest_pdf_file(pdf_bytes: bytes, filename: str) -> str:
    """Save uploaded PDF, parse sections/chunks, and store in SQLite + ChromaDB."""
    ensure_directories()
    paper_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    safe_name = Path(filename).name
    dest_path = UPLOAD_DIR / f"{paper_id}_{safe_name}"
    dest_path.write_bytes(pdf_bytes)

    parsed = parse_pdf(dest_path)
    save_paper(paper_id=paper_id, filename=safe_name, parsed=parsed)
    return paper_id


def generate_paper_card(
    paper_id: str,
    progress_cb: Callable[[str], None] | None = None,
) -> PaperCard:
    """Map-Reduce summarization over paper sections to build a structured PaperCard."""
    sections = get_sections(paper_id, include_references=False)
    if not sections:
        raise ValueError("No readable sections found for this paper.")

    # Map step: summarize each section concisely (keep context small for 0.8B)
    section_notes: list[str] = []
    # Cap to first 10 non-reference sections to keep local inference fast
    target_sections = sections[:10]
    for idx, sec in enumerate(target_sections, start=1):
        if progress_cb:
            progress_cb(f"กำลังอ่านหัวข้อ {idx}/{len(target_sections)}: {sec['title']}")

        snippet = sec["content"][:3200]
        summary = chat(
            system_prompt=(
                "You are a precise scientific research assistant. "
                "Summarize the given paper section in 3-4 factual bullet points. "
                "Include key methods, datasets, and numbers if present. Do not invent facts."
            ),
            user_prompt=f"Section: {sec['title']} (p.{sec['page_start']}-{sec['page_end']})\n\n{snippet}",
            temperature=0.1,
            num_ctx=4096,
        )
        section_notes.append(f"### {sec['title']} (p.{sec['page_start']}-{sec['page_end']})\n{summary}")

    if progress_cb:
        progress_cb("กำลังสังเคราะห์ Paper Card...")

    # Reduce step: combine section notes into structured PaperCard
    combined_notes = "\n\n".join(section_notes)[:6500]
    card = chat_structured(
        system_prompt=(
            "You are a research paper analyst. Extract a structured PaperCard strictly from the provided section summaries. "
            "Be concise, accurate, and write 'thai_summary' in natural Thai."
        ),
        user_prompt=f"Section summaries:\n\n{combined_notes}",
        schema_model=PaperCard,
        temperature=0.1,
        num_ctx=4096,
    )
    save_paper_card(paper_id, card.model_dump())
    return card


def answer_question(paper_id: str, question: str, language: str = "Thai") -> tuple[str, list[dict]]:
    """Answer a user question grounded strictly in top-K retrieved chunks."""
    chunks = hybrid_search(paper_id=paper_id, query=question, top_k=TOP_K_RETRIEVAL)
    if not chunks:
        return "ไม่พบเนื้อหาที่เกี่ยวข้องในงานวิจัยนี้ครับ", []

    context_blocks = []
    for c in chunks:
        page_label = f"p.{c['page_start']}" if c["page_start"] == c["page_end"] else f"p.{c['page_start']}-{c['page_end']}"
        context_blocks.append(f"[{c['section_title']}, {page_label}]\n{c['text']}")

    context_text = "\n\n---\n\n".join(context_blocks)
    lang_instruction = (
        "Answer in clear, natural Thai (keep technical terms in English where helpful)."
        if language == "Thai"
        else "Answer in clear, concise English."
    )

    answer = chat(
        system_prompt=(
            "You are a research paper Q&A assistant. "
            "Answer the question ONLY using the provided excerpts. "
            "Always cite the source using [Section, p.X] format. "
            "If the answer is not in the excerpts, explicitly say you cannot find it in the paper. "
            f"{lang_instruction}"
        ),
        user_prompt=f"Excerpts:\n{context_text}\n\nQuestion: {question}",
        temperature=0.2,
        num_ctx=4096,
    )
    return answer, chunks


def explain_section(section_title: str, content: str, mode: str = "อธิบายเป็นภาษาไทยเข้าใจง่าย") -> str:
    """Translate or explain a single paper section for easy reading."""
    snippet = content[:3600]
    if mode == "แปลเป็นไทยแบบคงศัพท์เทคนิค":
        instruction = (
            "Translate this academic paper section into natural Thai. "
            "Keep important technical terms in English in parentheses."
        )
    elif mode == "สรุปประเด็นสำคัญ (Bullet)":
        instruction = (
            "Summarize the key takeaways of this section into 4-6 concise bullet points in Thai."
        )
    else:
        instruction = (
            "Explain this academic paper section in simple, easy-to-understand Thai. "
            "Break down complex concepts clearly."
        )

    return chat(
        system_prompt=f"You are an expert research mentor. {instruction}",
        user_prompt=f"Section: {section_title}\n\n{snippet}",
        temperature=0.2,
        num_ctx=4096,
    )
