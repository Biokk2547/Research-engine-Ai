"""Core AI workflows for reading research papers with Qwen3.5-0.8B."""

from __future__ import annotations

import hashlib
import re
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


_INLINE_CIT_RE = re.compile(r"\[\s*\d+(?:\s*[-,–]\s*\d+)*\s*\]")
_URL_RE = re.compile(r"https?://\S+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SIGNAL_WORDS = (
    "propose",
    "method",
    "approach",
    "architecture",
    "dataset",
    "benchmark",
    "experiment",
    "result",
    "achieve",
    "outperform",
    "accuracy",
    "latency",
    "limitation",
    "future",
    "challenge",
    "problem",
)


def _compress_text(text: str, budget: int) -> str:
    """Deterministically compress section text by stripping citations/URLs and keeping high-signal sentences."""
    cleaned = _INLINE_CIT_RE.sub("", text)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= budget:
        return cleaned

    sentences = _SENT_SPLIT_RE.split(cleaned)
    if len(sentences) <= 2:
        return cleaned[:budget].rsplit(" ", 1)[0] + "..."

    scored: list[tuple[int, int, str]] = []
    last_idx = len(sentences) - 1
    for i, sent in enumerate(sentences):
        score = 0
        if i == 0 or i == last_idx:
            score += 3
        lower = sent.lower()
        if any(w in lower for w in _SIGNAL_WORDS):
            score += 2
        if re.search(r"\d+(?:\.\d+)?%?", sent):
            score += 2
        scored.append((score, i, sent))

    # Pick highest-scoring sentences within budget, then restore original order
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen_indices: list[int] = []
    used = 0
    for _, i, sent in scored:
        if used + len(sent) + 1 <= budget or not chosen_indices:
            chosen_indices.append(i)
            used += len(sent) + 1
    chosen_indices.sort()
    return " ".join(sentences[i] for i in chosen_indices)[:budget]


def _build_compressed_digest(sections: list[dict], max_chars: int = 6200) -> str:
    """Pack non-reference sections into a single compact digest for 1-pass stuffing."""
    target_sections = sections[:10]
    per_sec_budget = max(350, max_chars // max(len(target_sections), 1))
    blocks: list[str] = []
    for sec in target_sections:
        compact = _compress_text(sec["content"], per_sec_budget)
        if compact:
            blocks.append(f"[{sec['title']}]\n{compact}")
    return "\n\n".join(blocks)[:max_chars]


def generate_paper_card(
    paper_id: str,
    progress_cb: Callable[[str], None] | None = None,
) -> PaperCard:
    """Single-pass compressed stuffing over paper sections to build a structured PaperCard."""
    sections = get_sections(paper_id, include_references=False)
    if not sections:
        raise ValueError("No readable sections found for this paper.")

    if progress_cb:
        progress_cb(f"กำลังบีบอัดเนื้อหา {len(sections)} หัวข้อ (Single-pass Stuffing)...")

    digest = _build_compressed_digest(sections)

    if progress_cb:
        progress_cb("กำลังสกัด Paper Card ด้วย Qwen3.5-0.8B (1-Pass)...")

    card = chat_structured(
        system_prompt=(
            "Extract PaperCard JSON strictly from the paper digest. "
            "Be concise and factual; write 'thai_summary' in natural Thai."
        ),
        user_prompt=digest,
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
