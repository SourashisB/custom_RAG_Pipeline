import re
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z0-9']+")


def tokenize(s: str) -> List[str]:
    """Lowercase alphanumeric tokenization with apostrophes."""
    if not s:
        return []
    return [t.lower() for t in WORD_RE.findall(s)]


def build_vocabulary(texts: List[str], min_df: int = 2, max_df_ratio: float = 0.95) -> Tuple[Dict[str, int], List[List[str]]]:
    """
    Build vocabulary using document frequency thresholds.
    Returns:
      - vocab: term -> column index
      - docs_tokens: list of token lists per document
    """
    df_counts: Counter = Counter()
    docs_tokens: List[List[str]] = []
    for s in texts:
        tokens = tokenize(s)
        docs_tokens.append(tokens)
        df_counts.update(set(tokens))
    N = len(texts)
    vocab: Dict[str, int] = {}
    for term, df in df_counts.items():
        if df >= min_df and df <= max_df_ratio * N:
            vocab[term] = len(vocab)
    return vocab, docs_tokens


def compute_idf(vocab: Dict[str, int], docs_tokens: List[List[str]]) -> np.ndarray:
    """
    Compute smoothed IDF: log((N+1)/(df+1)) + 1
    """
    N = len(docs_tokens)
    V = len(vocab)
    df = np.zeros(V, dtype=np.int32)
    for tokens in docs_tokens:
        seen = set()
        for t in tokens:
            if t in vocab and t not in seen:
                df[vocab[t]] += 1
                seen.add(t)
    idf = np.log((N + 1) / (df + 1)) + 1.0
    return idf.astype(np.float32)


def tfidf_matrix(vocab: Dict[str, int], idf: np.ndarray, docs_tokens: List[List[str]]) -> np.ndarray:
    """
    Build an L2-normalized dense TF-IDF matrix of shape (N_docs, Vocab).
    """
    V = len(vocab)
    N = len(docs_tokens)
    X = np.zeros((N, V), dtype=np.float32)
    for i, tokens in enumerate(docs_tokens):
        tf = Counter(t for t in tokens if t in vocab)
        if not tf:
            continue
        row = np.zeros(V, dtype=np.float32)
        for t, cnt in tf.items():
            j = vocab[t]
            row[j] = float(cnt) * float(idf[j])
        norm = np.linalg.norm(row)
        if norm > 0:
            row /= norm
        X[i] = row
    return np.ascontiguousarray(X)


def fit_tfidf(df_chunks: pd.DataFrame, text_col: str = "text", min_df: int = 2, max_df_ratio: float = 0.95):
    """
    Fit TF-IDF on chunk texts, returning (vocab, idf, X).
    """
    texts = df_chunks[text_col].astype(str).tolist()
    vocab, docs_tokens = build_vocabulary(texts, min_df=min_df, max_df_ratio=max_df_ratio)
    idf = compute_idf(vocab, docs_tokens)
    X = tfidf_matrix(vocab, idf, docs_tokens)
    return vocab, idf, X


def transform_tfidf(query: str, vocab: Dict[str, int], idf: np.ndarray) -> np.ndarray:
    """
    Transform a query string into an L2-normalized TF-IDF vector aligned to vocab.
    """
    tokens = tokenize(query)
    tf = Counter(t for t in tokens if t in vocab)
    V = len(vocab)
    if not tf:
        return np.zeros(V, dtype=np.float32)
    vec = np.zeros(V, dtype=np.float32)
    for t, cnt in tf.items():
        j = vocab[t]
        vec[j] = float(cnt) * float(idf[j])
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec.astype(np.float32)