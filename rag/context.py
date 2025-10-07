from typing import List, Dict, Any


def build_context(results: List[Dict[str, Any]], max_chars: int = 2500, by_doc_diversity: bool = True) -> str:
    """
    Assemble a prompt context from retrieval results:
      - sort by score
      - enforce per-document diversity (optional)
      - respect character budget
      - include provenance headers
    """
    if not results:
        return ""

    results = sorted(results, key=lambda r: r.get("score", 0.0), reverse=True)
    used_docs = set()
    out_chunks = []
    total = 0

    # primary pass: one top chunk per document
    for r in results:
        doc_id = r.get("doc_id")
        text = str(r.get("text", "")).strip()
        if not text:
            continue
        if by_doc_diversity and doc_id in used_docs:
            continue
        estimated = len(text) + 100  # header and separators
        if total + estimated > max_chars:
            continue
        out_chunks.append((doc_id, r.get("chunk_id"), float(r.get("score", 0.0)), text))
        total += estimated
        used_docs.add(doc_id)

    # secondary pass: fill remaining budget with additional chunks regardless of doc diversity
    if by_doc_diversity and total < max_chars and len(out_chunks) < 3:
        for r in results:
            ch_id = r.get("chunk_id")
            if any(ch_id == oc[1] for oc in out_chunks):
                continue
            text = str(r.get("text", "")).strip()
            if not text:
                continue
            estimated = len(text) + 100
            if total + estimated > max_chars:
                break
            out_chunks.append((r.get("doc_id"), ch_id, float(r.get("score", 0.0)), text))
            total += estimated
            if total >= max_chars:
                break

    parts = []
    for doc_id, chunk_id, score, t in out_chunks:
        parts.append(f"[Source: {doc_id} | Chunk: {chunk_id} | Score: {score:.3f}]\n{t}")
    context = "\n\n---\n\n".join(parts)
    return context