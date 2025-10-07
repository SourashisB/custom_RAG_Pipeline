import os
import argparse
import pandas as pd

from rag.ingest import ingest_from_dir, ingest_from_csv, ingest_from_jsonl, unify_frames
from rag.preprocess import build_chunks
from rag.vectorize import fit_tfidf
from rag.index import save_index


def main():
    ap = argparse.ArgumentParser(description="Build TF-IDF index from data/")
    ap.add_argument("--data_dir", type=str, default="data", help="Path to data directory")
    ap.add_argument("--csv", type=str, default=None, help="Optional CSV file path")
    ap.add_argument("--csv_text_col", type=str, default="text", help="CSV text column")
    ap.add_argument("--jsonl", type=str, default=None, help="Optional JSONL file path")
    ap.add_argument("--jsonl_text_key", type=str, default="text", help="JSONL text key")
    ap.add_argument("--max_chars", type=int, default=900, help="Chunk character budget")
    ap.add_argument("--overlap_sentences", type=int, default=1, help="Chunk overlap in sentences")
    ap.add_argument("--min_df", type=int, default=2, help="Min document frequency for vocab")
    ap.add_argument("--max_df_ratio", type=float, default=0.95, help="Max document frequency ratio for vocab")
    ap.add_argument("--out_prefix", type=str, default="outputs/corpus", help="Output prefix")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)

    frames = []

    # Ingest from directory: supports .txt and .pdf out of the box
    if os.path.isdir(args.data_dir):
        print(f"Ingesting from directory: {args.data_dir}")
        frames.append(ingest_from_dir(args.data_dir, source_name="data"))

    # Optional CSV
    if args.csv and os.path.exists(args.csv):
        print(f"Ingesting CSV: {args.csv} (text_col={args.csv_text_col})")
        frames.append(ingest_from_csv(args.csv, text_col=args.csv_text_col, source_name="csv"))

    # Optional JSONL
    if args.jsonl and os.path.exists(args.jsonl):
        print(f"Ingesting JSONL: {args.jsonl} (text_key={args.jsonl_text_key})")
        frames.append(ingest_from_jsonl(args.jsonl, text_key=args.jsonl_text_key, source_name="jsonl"))

    df_docs = unify_frames(frames)
    print(f"Ingested {len(df_docs)} documents")

    if len(df_docs) == 0:
        print("No documents found. Exiting.")
        return

    df_chunks = build_chunks(df_docs, max_chars=args.max_chars, overlap_sentences=args.overlap_sentences)
    print(f"Created {len(df_chunks)} chunks")

    vocab, idf, X = fit_tfidf(df_chunks, text_col="text", min_df=args.min_df, max_df_ratio=args.max_df_ratio)
    print(f"Vocab size: {len(vocab)}, Matrix: {X.shape}")

    save_index(X, vocab, idf, df_chunks, out_prefix=args.out_prefix)
    print(f"Saved index to: {args.out_prefix}_tfidf.npz / _vocab.json / _chunks.csv")


if __name__ == "__main__":
    main()