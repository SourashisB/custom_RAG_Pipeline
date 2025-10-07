import os
import re
import json
import hashlib
import subprocess
import shutil
from typing import List, Dict, Any, Optional, Iterable, Tuple
import pandas as pd


def _stable_id(s: str) -> str:
    """Create a stable SHA-1 hash ID from a string."""
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _read_text_file(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            return fh.read()
    except Exception:
        return None


def ingest_from_txt_dir(dir_path: str, source_name: str = "txt_dir") -> pd.DataFrame:
    """
    Recursively ingest all .txt files from a directory into a DataFrame.
    Columns: id, source, path, text, meta
    """
    rows: List[Dict[str, Any]] = []
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.lower().endswith(".txt"):
                p = os.path.join(root, f)
                text = _read_text_file(p)
                if text is None:
                    continue
                rows.append({
                    "id": _stable_id(f"{source_name}:{p}:{len(text)}"),
                    "source": source_name,
                    "path": p,
                    "text": text,
                    "meta": {}
                })
    return pd.DataFrame(rows)


def ingest_from_csv(csv_path: str, text_col: str, source_name: str = "csv") -> pd.DataFrame:
    """
    Ingest rows from a CSV file; one column contains the text.
    Other columns are preserved as metadata dict per row.
    """
    df = pd.read_csv(csv_path)
    out: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        text = str(row[text_col]) if text_col in df.columns else ""
        meta = {k: (row[k] if pd.notna(row[k]) else None) for k in df.columns if k != text_col}
        out.append({
            "id": _stable_id(f"{source_name}:{csv_path}:{i}:{len(text)}"),
            "source": source_name,
            "path": csv_path,
            "text": text,
            "meta": meta
        })
    return pd.DataFrame(out)


def ingest_from_jsonl(jsonl_path: str, text_key: str, source_name: str = "jsonl") -> pd.DataFrame:
    """
    Ingest records from a JSONL file; one field contains the text.
    Other keys become metadata.
    """
    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = str(obj.get(text_key, ""))
            meta = {k: v for k, v in obj.items() if k != text_key}
            rows.append({
                "id": _stable_id(f"{source_name}:{jsonl_path}:{i}:{len(text)}"),
                "source": source_name,
                "path": jsonl_path,
                "text": text,
                "meta": meta
            })
    return pd.DataFrame(rows)


# -----------------------------
# PDF ingestion
# -----------------------------

def _pdf_to_text_pdftotext(pdf_path: str) -> Optional[str]:
    """
    Use 'pdftotext' if available on the system to extract text.
    Returns the extracted text or None if fails or not available.
    """
    if not shutil.which("pdftotext"):
        return None
    try:
        # Write to stdout with '-layout' to preserve some formatting
        result = subprocess.run(
            ["pdftotext", "-layout", pdf_path, "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        text = result.stdout.decode("utf-8", errors="ignore")
        return text
    except Exception:
        return None


def _pdf_to_text_naive(pdf_path: str) -> Optional[str]:
    """
    Extremely naive PDF text extractor that scans for text objects (Tj/TJ).
    This will only work on some simple PDFs. Provided as a fallback
    when pdftotext is unavailable. For robust extraction, install poppler (pdftotext).
    """
    try:
        with open(pdf_path, "rb") as f:
            data = f.read()
    except Exception:
        return None

    try:
        s = data.decode("latin-1", errors="ignore")
    except Exception:
        return None

    # Attempt to capture sequences of parentheses used in Tj/TJ operators.
    # This is a heuristic and will not handle encoding/cmaps/streams properly.
    text_fragments: List[str] = []

    # Extract literal strings within parentheses that are followed by Tj or present in TJ arrays.
    # 1) Simple Tj: (text) Tj
    simple_matches = re.findall(r"\(([^()]*)\)\s*Tj", s)
    text_fragments.extend(simple_matches)

    # 2) TJ arrays: [(text1) number (text2) ...] TJ
    array_matches = re.findall(r"\[([^\]]+)\]\s*TJ", s)
    for arr in array_matches:
        # Pull all (...) groups inside the array
        parts = re.findall(r"\(([^()]*)\)", arr)
        text_fragments.extend(parts)

    # Replace common PDF escape sequences
    cleaned = []
    for frag in text_fragments:
        frag = frag.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
        cleaned.append(frag)

    text = "\n".join(cleaned)
    if text.strip() == "":
        return None
    return text


def ingest_from_pdf_dir(dir_path: str, source_name: str = "pdf_dir") -> pd.DataFrame:
    """
    Recursively ingest all .pdf files from a directory by converting to text.
    Prefers 'pdftotext' if available; otherwise uses a naive fallback.
    """
    rows: List[Dict[str, Any]] = []
    for root, _, files in os.walk(dir_path):
        for f in files:
            if f.lower().endswith(".pdf"):
                p = os.path.join(root, f)
                text = _pdf_to_text_pdftotext(p)
                if text is None:
                    text = _pdf_to_text_naive(p)
                if text is None:
                    continue
                rows.append({
                    "id": _stable_id(f"{source_name}:{p}:{len(text)}"),
                    "source": source_name,
                    "path": p,
                    "text": text,
                    "meta": {"ext": "pdf", "extractor": "pdftotext" if shutil.which("pdftotext") else "naive"}
                })
    return pd.DataFrame(rows)


# -----------------------------
# Generic directory ingest
# -----------------------------

def ingest_from_dir(dir_path: str, source_name: str = "data_dir") -> pd.DataFrame:
    """
    Ingest supported file types from a directory:
      - .txt via direct read
      - .csv via pandas (requires specifying text column later; skipped here)
      - .jsonl via pandas/json (requires specifying text key later; skipped here)
      - .pdf via pdftotext or naive fallback
    For CSV/JSONL, prefer using ingest_from_csv/ingest_from_jsonl directly where you
    can specify the text field. This function focuses on .txt and .pdf.
    """
    frames: List[pd.DataFrame] = []
    if not os.path.isdir(dir_path):
        return pd.DataFrame(columns=["id", "source", "path", "text", "meta"])

    # TXT
    frames.append(ingest_from_txt_dir(dir_path, source_name=f"{source_name}_txt"))

    # PDF
    frames.append(ingest_from_pdf_dir(dir_path, source_name=f"{source_name}_pdf"))

    # Combine
    df = unify_frames(frames)
    return df


def unify_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    """
    Concatenate multiple DataFrames into a unified corpus.
    Drops empty texts and resets the index.
    """
    frames = [f for f in frames if f is not None and len(f) > 0]
    if not frames:
        return pd.DataFrame(columns=["id", "source", "path", "text", "meta"])
    df = pd.concat(frames, ignore_index=True)
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().ne("")]
    df = df.drop_duplicates(subset=["id"]).reset_index(drop=True)
    return df