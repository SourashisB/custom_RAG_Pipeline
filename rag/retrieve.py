from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from .vectorize import transform_tfidf


def cosine_topk(X: np.ndarray, qvec: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute top-k indices by cosine similarity (dot product with L2-normalized rows).
    Returns sorted indices and corresponding scores (descending).
    """
    if X.shape[1] != qvec.shape[0]:
        raise ValueError(f"Dim mismatch: X has {X.shape[1]} cols, qvec has {qvec.shape[0]}")
    sims = X @ qvec  # shape (N,)
    if k >= len(sims):
        idx = np.argsort(-sims)
    else:
        idx = np.argpartition(-sims, k)[:k]
        idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]


def retrieve(query: str, X: np.ndarray, vocab: Dict[str, int], idf: np.ndarray,
             df_chunks: pd.DataFrame, k: int = 5, min_score: float = 0.0) -> List[Dict[str, Any]]:
    """
    Retrieve top-k chunks for a query.
    Returns list of dicts with original chunk row fields plus 'score'.
    """
    qvec = transform_tfidf(query, vocab, idf)
    if np.all(qvec == 0):
        return []
    idx, scores = cosine_topk(X, qvec, k=k)
    results: List[Dict[str, Any]] = []
    for i, s in zip(idx, scores):
        if s < min_score:
            continue
        row = df_chunks.iloc[int(i)].to_dict()
        row["score"] = float(s)
        results.append(row)
    return results