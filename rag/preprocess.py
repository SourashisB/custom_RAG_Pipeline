import re
from typing import List, Dict, Any
import pandas as pd


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")


def basic_clean(s: str) -> str:
    """
    Minimal cleanup: collapse whitespace and trim.
    Suitable for noisy PDF text too.
    """
    s = s.replace("\r", " ").replace("\n", " ")
    s = _WS_RE.sub(" ", s).strip()
    return s


def sentence_split(s: str) -> List[str]:
    """
    Naive sentence splitter on punctuation boundaries.
    """
    if not s:
        return []
    parts = _SENT_SPLIT_RE.split(s)
    return [p.strip() for p in parts if p and p.strip()]


def chunk_by_sentences(text: str, max_chars: int = 900, overlap_sentences: int = 1) -> List[str]:
    """
    Build chunks by aggregating sentences up to a character budget.
    Overlap helps preserve continuity across chunks.
    """
    sents = sentence_split(text)
    if not sents:
        return []
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    for sent in sents:
        sent_len = len(sent)
        if current and (current_len + sent_len + 1 > max_chars):
            chunks.append(" ".join(current))
            # apply overlap
            if overlap_sentences > 0:
                current = current[-overlap_sentences:]
            else:
                current = []
            current_len = sum(len(x) for x in current) + max(0, len(current) - 1)

        current.append(sent)
        current_len += sent_len + 1

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(df_docs: pd.DataFrame, max_chars: int = 900, overlap_sentences: int = 1) -> pd.DataFrame:
    """
    Convert documents into chunk rows aligned for indexing.
    Output columns: doc_id, chunk_id, source, path, text, meta
    """
    rows: List[Dict[str, Any]] = []
    for _, row in df_docs.iterrows():
        text = basic_clean(str(row.get("text", "")))
        if not text:
            continue
        chunks = chunk_by_sentences(text, max_chars=max_chars, overlap_sentences=overlap_sentences)
        for i, ch in enumerate(chunks):
            rows.append({
                "doc_id": row.get("id"),
                "chunk_id": f"{row.get('id')}::ch{i}",
                "source": row.get("source"),
                "path": row.get("path"),
                "text": ch,
                "meta": row.get("meta", {})
            })
    return pd.DataFrame(rows)