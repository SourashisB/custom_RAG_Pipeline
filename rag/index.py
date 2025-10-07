import json
from typing import Dict
import numpy as np
import pandas as pd


def save_index(X: np.ndarray, vocab: Dict[str, int], idf: np.ndarray, df_chunks: pd.DataFrame, out_prefix: str):
    """
    Persist the TF-IDF matrix, IDF vector, vocabulary, and chunk metadata.
    Files:
      - {prefix}_tfidf.npz  (arrays: X, idf)
      - {prefix}_vocab.json
      - {prefix}_chunks.csv
    """
    np.savez_compressed(f"{out_prefix}_tfidf.npz", X=X, idf=idf)
    with open(f"{out_prefix}_vocab.json", "w", encoding="utf-8") as fh:
        json.dump(vocab, fh, ensure_ascii=False)
    df_chunks.to_csv(f"{out_prefix}_chunks.csv", index=False)


def load_index(prefix: str):
    """
    Load persisted index artifacts.
    Returns: X, vocab, idf, df_chunks
    """
    data = np.load(f"{prefix}_tfidf.npz")
    X = data["X"]
    idf = data["idf"]
    with open(f"{prefix}_vocab.json", "r", encoding="utf-8") as fh:
        vocab = json.load(fh)
    df_chunks = pd.read_csv(f"{prefix}_chunks.csv")
    return X, vocab, idf, df_chunks