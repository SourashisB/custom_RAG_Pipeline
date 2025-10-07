# Minimal RAG Pipeline (Pure Python + NumPy/pandas)

A from-scratch Retrieval-Augmented Generation (RAG) stack implemented with only Python standard library, NumPy, and pandas. It covers data ingestion, preprocessing/chunking, indexing (TF‑IDF), retrieval (cosine similarity), and context construction—no external NLP/LLM/vector DB dependencies.

# Features

1. Ingestion from TXT directories, CSV, and JSONL
2. Lightweight text cleaning and sentence-based chunking with overlap
3. Pure NumPy TF‑IDF vectorizer with L2 normalization
4. Fast cosine similarity retrieval via matrix-vector dot product
5. Context builder with diversity heuristics and character budget
6. Deterministic IDs and reproducible artifacts
7. Simple on-disk index persistence (NPZ, CSV, JSON)

# How It Works

Ingestion: Normalizes varied sources into a DataFrame: id, source, path, text, meta.

Preprocessing: Basic cleanup, naive sentence splitting, chunking into ~700-char windows with overlap to preserve context continuity.


Indexing:

Tokenize on alphanumerics

Build vocabulary with min_df/max_df thresholds

Compute smoothed IDF and L2-normalized TF‑IDF vectors (NumPy dense matrix)

Retrieval: Transform the query into a TF‑IDF vector and compute dot products X @ q (cosine similarity due to L2 norm). Select top‑k.

Context: Enforce per-document diversity, honor a character budget, and format chunks with provenance and scores.
