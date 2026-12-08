"""Local storage (SQLite) and Hybrid Search (BM25 + TF-IDF Cosine RRF, 100% offline)."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import SQLITE_PATH, ensure_directories
from src.ingestion import ParsedPaper

TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0E00-\u0E7F]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _char_ngrams(text: str, n: int = 3) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


@contextmanager
def _get_conn() -> Iterator[sqlite3.Connection]:
    ensure_directories()
    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create SQLite tables if they do not exist."""
    with _get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                title TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                paper_card_json TEXT
            );

            CREATE TABLE IF NOT EXISTS sections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT NOT NULL,
                section_index INTEGER NOT NULL,
                title TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                content TEXT NOT NULL,
                is_reference INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                paper_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                section_title TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                text TEXT NOT NULL,
                FOREIGN KEY (paper_id) REFERENCES papers(id) ON DELETE CASCADE
            );
            """
        )


def save_paper(paper_id: str, filename: str, parsed: ParsedPaper) -> None:
    """Persist parsed paper, sections, and chunks to SQLite."""
    init_db()
    now = datetime.now(timezone.utc).isoformat()

    with _get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO papers (id, filename, title, page_count, created_at, paper_card_json)
            VALUES (?, ?, ?, ?, ?, NULL)
            """,
            (paper_id, filename, parsed.title, parsed.page_count, now),
        )
        conn.execute("DELETE FROM sections WHERE paper_id = ?", (paper_id,))
        conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))

        conn.executemany(
            """
            INSERT INTO sections (paper_id, section_index, title, page_start, page_end, content, is_reference)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    paper_id,
                    s.section_index,
                    s.title,
                    s.page_start,
                    s.page_end,
                    s.content,
                    1 if s.is_reference else 0,
                )
                for s in parsed.sections
            ],
        )

        chunk_rows = [
            (
                f"{paper_id}::{c.chunk_index}",
                paper_id,
                c.chunk_index,
                c.section_title,
                c.page_start,
                c.page_end,
                c.text,
            )
            for c in parsed.chunks
        ]
        conn.executemany(
            """
            INSERT INTO chunks (id, paper_id, chunk_index, section_title, page_start, page_end, text)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            chunk_rows,
        )


def list_papers() -> list[dict[str, Any]]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, filename, title, page_count, created_at, paper_card_json FROM papers ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_paper(paper_id: str) -> dict[str, Any] | None:
    init_db()
    with _get_conn() as conn:
        row = conn.execute(
            "SELECT id, filename, title, page_count, created_at, paper_card_json FROM papers WHERE id = ?",
            (paper_id,),
        ).fetchone()
    if not row:
        return None
    data = dict(row)
    if data.get("paper_card_json"):
        try:
            data["paper_card"] = json.loads(data["paper_card_json"])
        except json.JSONDecodeError:
            data["paper_card"] = None
    else:
        data["paper_card"] = None
    return data


def get_sections(paper_id: str, include_references: bool = True) -> list[dict[str, Any]]:
    init_db()
    query = (
        "SELECT section_index, title, page_start, page_end, content, is_reference "
        "FROM sections WHERE paper_id = ?"
    )
    if not include_references:
        query += " AND is_reference = 0"
    query += " ORDER BY section_index ASC"
    with _get_conn() as conn:
        rows = conn.execute(query, (paper_id,)).fetchall()
    return [dict(r) for r in rows]


def save_paper_card(paper_id: str, card: dict[str, Any]) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute(
            "UPDATE papers SET paper_card_json = ? WHERE id = ?",
            (json.dumps(card, ensure_ascii=False), paper_id),
        )


def delete_paper(paper_id: str) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
        conn.execute("DELETE FROM sections WHERE paper_id = ?", (paper_id,))
        conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))


def _tfidf_cosine_scores(docs_tokens: list[list[str]], query_tokens: list[str]) -> list[float]:
    """Compute TF-IDF cosine similarity between query and each document."""
    if not query_tokens or not docs_tokens:
        return [0.0] * len(docs_tokens)

    n_docs = len(docs_tokens)
    df: Counter[str] = Counter()
    for doc in docs_tokens:
        df.update(set(doc))

    vocab = list(set(query_tokens) | set(df.keys()))
    vocab_idx = {term: i for i, term in enumerate(vocab)}
    idf = np.array([math.log((1 + n_docs) / (1 + df.get(term, 0))) + 1.0 for term in vocab])

    q_counts = Counter(query_tokens)
    q_vec = np.zeros(len(vocab), dtype=np.float32)
    for term, cnt in q_counts.items():
        if term in vocab_idx:
            q_vec[vocab_idx[term]] = cnt * idf[vocab_idx[term]]
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return [0.0] * n_docs
    q_vec /= q_norm

    scores: list[float] = []
    for doc in docs_tokens:
        if not doc:
            scores.append(0.0)
            continue
        d_counts = Counter(doc)
        d_vec = np.zeros(len(vocab), dtype=np.float32)
        for term, cnt in d_counts.items():
            d_vec[vocab_idx[term]] = cnt * idf[vocab_idx[term]]
        d_norm = np.linalg.norm(d_vec)
        scores.append(float(np.dot(d_vec, q_vec) / d_norm) if d_norm > 0 else 0.0)
    return scores


def hybrid_search(paper_id: str, query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Retrieve top-K chunks using Reciprocal Rank Fusion over BM25 + Char/Word TF-IDF."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT id, chunk_index, section_title, page_start, page_end, text FROM chunks WHERE paper_id = ? ORDER BY chunk_index ASC",
            (paper_id,),
        ).fetchall()

    if not rows:
        return []

    chunk_map: dict[str, dict[str, Any]] = {r["id"]: dict(r) for r in rows}
    all_ids = list(chunk_map.keys())
    rrf_scores: dict[str, float] = {cid: 0.0 for cid in all_ids}

    # 1. BM25 word-level ranking
    word_corpus = [_tokenize(f"{chunk_map[cid]['section_title']} {chunk_map[cid]['text']}") for cid in all_ids]
    query_words = _tokenize(query)
    if query_words and any(word_corpus):
        bm25 = BM25Okapi(word_corpus)
        bm25_scores = bm25.get_scores(query_words)
        bm25_ranked = sorted(zip(all_ids, bm25_scores), key=lambda x: x[1], reverse=True)
        for rank, (cid, score) in enumerate(bm25_ranked[: max(top_k * 2, 10)], start=1):
            if score > 0:
                rrf_scores[cid] += 1.0 / (60 + rank)

    # 2. Subword (3-gram + word) TF-IDF cosine ranking
    subword_corpus = [_tokenize(chunk_map[cid]["text"]) + _char_ngrams(chunk_map[cid]["text"], 3) for cid in all_ids]
    query_subwords = _tokenize(query) + _char_ngrams(query, 3)
    tfidf_scores = _tfidf_cosine_scores(subword_corpus, query_subwords)
    tfidf_ranked = sorted(zip(all_ids, tfidf_scores), key=lambda x: x[1], reverse=True)
    for rank, (cid, score) in enumerate(tfidf_ranked[: max(top_k * 2, 10)], start=1):
        if score > 0:
            rrf_scores[cid] += 1.0 / (60 + rank)

    ranked_ids = sorted(all_ids, key=lambda cid: rrf_scores[cid], reverse=True)
    return [chunk_map[cid] for cid in ranked_ids[:top_k]]
