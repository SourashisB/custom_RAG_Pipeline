import argparse
from rag.index import load_index
from rag.retrieve import retrieve
from rag.context import build_context


def main():
    ap = argparse.ArgumentParser(description="Query the TF-IDF index")
    ap.add_argument("--index_prefix", type=str, default="outputs/corpus", help="Index prefix (outputs/corpus)")
    ap.add_argument("--query", type=str, required=True, help="Query text")
    ap.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve")
    ap.add_argument("--max_chars", type=int, default=2000, help="Max characters for context")
    args = ap.parse_args()

    X, vocab, idf, df_chunks = load_index(args.index_prefix)
    results = retrieve(args.query, X, vocab, idf, df_chunks, k=args.k)
    context = build_context(results, max_chars=args.max_chars)

    print("== Retrieved context ==\n")
    print(context)


if __name__ == "__main__":
    main()