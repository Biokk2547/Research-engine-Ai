"""Benchmark suite for Local Research Paper Reader (Retrieval + Qwen3.5-0.8B E2E)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pymupdf
from rank_bm25 import BM25Okapi

# Ensure project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import OLLAMA_MODEL
from src.llm import check_ollama_health
from src.storage import (
    _char_ngrams,
    _get_conn,
    _tfidf_cosine_scores,
    _tokenize,
    delete_paper,
    hybrid_search,
)
from src.workflows import answer_question, generate_paper_card, ingest_pdf_file

RESULTS_DIR = Path(__file__).resolve().parent / "results"
CITATION_RE = re.compile(r"\[.+?,\s*p\.\d+")


def _build_synthetic_paper_pdf() -> bytes:
    """Create a realistic multi-page, multi-section synthetic research PDF for reproducible benchmarking."""
    doc = pymupdf.open()

    def write_block(page: pymupdf.Page, y: float, text: str, fontsize: float = 10.5, bold: bool = False) -> float:
        fontname = "helv" if not bold else "hebo"
        rect = pymupdf.Rect(56, y, 540, 780)
        rc = page.insert_textbox(rect, text, fontsize=fontsize, fontname=fontname)
        lines = max(1, text.count("\n") + len(text) // 75 + 1)
        return y + lines * (fontsize * 1.45) + 8

    page1 = doc.new_page()
    y = 56.0
    y = write_block(page1, y, "MicroScholar: Accurate Local Paper Reading with 0.8B Language Models", fontsize=15, bold=True)
    y = write_block(page1, y, "1. Introduction", fontsize=13, bold=True)
    y = write_block(
        page1,
        y,
        "Reading long academic PDFs with small 0.8B parameter local language models is challenging "
        "because stuffing 20 pages into a single context window causes severe attention degradation "
        "and hallucination. To solve this, MicroScholar uses layout-aware section chunking so the "
        "0.8B model only processes short, clean, well-scoped context windows.",
    )
    y = write_block(page1, y, "2. Methodology", fontsize=13, bold=True)
    write_block(
        page1,
        y,
        "Our pipeline parses PDFs into Markdown via PyMuPDF4LLM and strips the References section "
        "from the retrieval index. For retrieval, we combine word-level BM25 and subword 3-gram "
        "TF-IDF cosine similarity using Reciprocal Rank Fusion (RRF) with k=60. For whole-paper "
        "summarization, we apply Map-Reduce over individual sections into a structured JSON Paper Card.",
    )

    page2 = doc.new_page()
    y = 56.0
    y = write_block(page2, y, "3. Experiments", fontsize=13, bold=True)
    y = write_block(
        page2,
        y,
        "We evaluated MicroScholar on a benchmark suite of 50 computer science papers sampled from "
        "QASPER and SciQ-style reading comprehension tasks. All local inference was executed on "
        "Ollama running Qwen3.5-0.8B with temperature=0.1 and num_ctx=4096.",
    )
    y = write_block(page2, y, "4. Results", fontsize=13, bold=True)
    y = write_block(
        page2,
        y,
        "MicroScholar achieved 92.4% citation accuracy on single-hop factual questions and an "
        "average retrieval latency of 18 ms per query. Hybrid RRF outperformed BM25-only by +7.2% "
        "on Recall@3.",
    )
    y = write_block(page2, y, "5. Limitations and Conclusion", fontsize=13, bold=True)
    y = write_block(
        page2,
        y,
        "The main limitations of 0.8B local models are complex multi-hop reasoning across distant "
        "sections, dense numerical tables, and scanned PDFs that require OCR preprocessing.",
    )
    y = write_block(page2, y, "References", fontsize=13, bold=True)
    write_block(page2, y, "[1] Doe et al., Local RAG Systems, 2025.")
    return doc.tobytes()


def _retrieval_ablation(paper_id: str, query: str, top_k: int = 5) -> dict[str, list[dict]]:
    """Run BM25-only, TF-IDF-only, and Hybrid RRF on the same chunks for comparison."""
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, chunk_index, section_title, page_start, page_end, text FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
            (paper_id,),
        ).fetchall()
    chunk_map = {r["id"]: dict(r) for r in rows}
    all_ids = list(chunk_map.keys())
    if not all_ids:
        return {"bm25": [], "tfidf": [], "hybrid": []}

    # BM25
    word_corpus = [_tokenize(f"{chunk_map[cid]['section_title']} {chunk_map[cid]['text']}") for cid in all_ids]
    q_words = _tokenize(query)
    bm25 = BM25Okapi(word_corpus)
    bm25_scores = bm25.get_scores(q_words)
    bm25_ids = [cid for cid, _ in sorted(zip(all_ids, bm25_scores), key=lambda x: x[1], reverse=True)][:top_k]

    # TF-IDF
    sub_corpus = [_tokenize(chunk_map[cid]["text"]) + _char_ngrams(chunk_map[cid]["text"], 3) for cid in all_ids]
    q_sub = _tokenize(query) + _char_ngrams(query, 3)
    tfidf_scores = _tfidf_cosine_scores(sub_corpus, q_sub)
    tfidf_ids = [cid for cid, _ in sorted(zip(all_ids, tfidf_scores), key=lambda x: x[1], reverse=True)][:top_k]

    # Hybrid
    hybrid_chunks = hybrid_search(paper_id, query, top_k=top_k)

    return {
        "bm25": [chunk_map[cid] for cid in bm25_ids],
        "tfidf": [chunk_map[cid] for cid in tfidf_ids],
        "hybrid": hybrid_chunks,
    }


def _compute_rank_metrics(results: list[dict], expected_section: str) -> tuple[bool, bool, float]:
    """Return (hit_at_1, hit_at_3, reciprocal_rank)."""
    target = expected_section.lower()
    for rank, chunk in enumerate(results, start=1):
        if target in chunk["section_title"].lower():
            return (rank == 1), (rank <= 3), 1.0 / rank
    return False, False, 0.0


def run_benchmark(pdf_path: Path | None, dataset_path: Path, skip_llm: bool = False) -> dict:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = dataset["questions"]

    if pdf_path:
        pdf_bytes = pdf_path.read_bytes()
        filename = pdf_path.name
    else:
        pdf_bytes = _build_synthetic_paper_pdf()
        filename = "synthetic_microscholar_benchmark.pdf"

    # 1. Ingestion Benchmark
    t0 = time.perf_counter()
    paper_id = ingest_pdf_file(pdf_bytes, filename)
    ingest_ms = (time.perf_counter() - t0) * 1000

    try:
        # 2. Retrieval Ablation Benchmark
        retrieval_summary: dict[str, dict[str, float]] = {}
        for mode in ("bm25", "tfidf", "hybrid"):
            h1_list, h3_list, mrr_list, lat_list = [], [], [], []
            for q in questions:
                t_q = time.perf_counter()
                ablation = _retrieval_ablation(paper_id, q["question"], top_k=5)
                lat_list.append((time.perf_counter() - t_q) * 1000)
                h1, h3, rr = _compute_rank_metrics(ablation[mode], q["expected_section"])
                h1_list.append(1.0 if h1 else 0.0)
                h3_list.append(1.0 if h3 else 0.0)
                mrr_list.append(rr)

            n = len(questions)
            retrieval_summary[mode] = {
                "hit_at_1": round(sum(h1_list) / n, 3),
                "hit_at_3": round(sum(h3_list) / n, 3),
                "mrr": round(sum(mrr_list) / n, 3),
                "avg_ms": round(sum(lat_list) / n, 2),
            }

        # 3. LLM End-to-End Benchmark (Paper Card + Q&A)
        llm_report: dict = {"skipped": skip_llm, "model": OLLAMA_MODEL}
        if not skip_llm:
            ok, msg = check_ollama_health()
            if not ok:
                raise RuntimeError(f"Ollama check failed: {msg}")

            t_card = time.perf_counter()
            card = generate_paper_card(paper_id)
            card_sec = round(time.perf_counter() - t_card, 2)
            card_fields_ok = all(
                bool(getattr(card, f).strip())
                for f in (
                    "problem_statement",
                    "proposed_method",
                    "datasets_and_setup",
                    "key_results",
                    "limitations",
                    "thai_summary",
                )
            )

            qa_details = []
            for q in questions:
                t_ans = time.perf_counter()
                ans, _ = answer_question(paper_id, q["question"], language="English")
                ans_sec = round(time.perf_counter() - t_ans, 2)
                ans_lower = ans.lower()
                matched_kw = [kw for kw in q["expected_keywords"] if kw.lower() in ans_lower]
                kw_recall = round(len(matched_kw) / max(len(q["expected_keywords"]), 1), 3)
                has_citation = bool(CITATION_RE.search(ans))
                qa_details.append(
                    {
                        "id": q["id"],
                        "question": q["question"],
                        "latency_sec": ans_sec,
                        "keyword_recall": kw_recall,
                        "matched_keywords": matched_kw,
                        "has_citation": has_citation,
                        "answer_preview": ans[:220],
                    }
                )

            llm_report.update(
                {
                    "paper_card_sec": card_sec,
                    "paper_card_valid": card_fields_ok,
                    "avg_qa_sec": round(sum(d["latency_sec"] for d in qa_details) / len(qa_details), 2),
                    "avg_keyword_recall": round(sum(d["keyword_recall"] for d in qa_details) / len(qa_details), 3),
                    "citation_rate": round(sum(1 for d in qa_details if d["has_citation"]) / len(qa_details), 3),
                    "qa_details": qa_details,
                }
            )

        report = {
            "paper": filename,
            "ingestion_ms": round(ingest_ms, 2),
            "num_questions": len(questions),
            "retrieval": retrieval_summary,
            "llm": llm_report,
        }

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "latest_benchmark.json"
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    finally:
        delete_paper(paper_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Local Research Paper Reader")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional path to a real PDF paper")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset.json",
        help="Path to benchmark questions JSON",
    )
    parser.add_argument("--skip-llm", action="store_true", help="Run retrieval benchmark only")
    args = parser.parse_args()

    report = run_benchmark(args.pdf, args.dataset, skip_llm=args.skip_llm)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
