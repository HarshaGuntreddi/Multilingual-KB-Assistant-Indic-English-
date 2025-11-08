from typing import List, Dict, Any
import json
import os

from rank_bm25 import BM25Okapi

from indic_normalizer import normalize
from config import log

_FAQS_FILE = "faqs.example.json"

bm25 = None
bm25_docs: List[Dict[str, Any]] = []
bm25_tokens: List[List[str]] = []


def _simple_tokenize(text: str) -> List[str]:
    return normalize(text).lower().split()


def load_bm25(path: str = _FAQS_FILE):
    global bm25, bm25_docs, bm25_tokens

    if not os.path.exists(path):
        log(f"bm25: no {path}, skip")
        bm25 = None
        bm25_docs = []
        bm25_tokens = []
        return

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    bm25_docs = data
    bm25_tokens = []
    for row in data:
        full = f"{row.get('question', '')} {row.get('answer', '')}"
        bm25_tokens.append(_simple_tokenize(full))

    if bm25_tokens:
        bm25 = BM25Okapi(bm25_tokens)
        log(f"bm25: loaded {len(bm25_tokens)} docs from {path}")
    else:
        bm25 = None


def bm25_search(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    if not bm25 or not bm25_docs:
        return []

    q_tokens = _simple_tokenize(query)
    scores = bm25.get_scores(q_tokens)

    ranked = sorted(
        [
            (i, float(scores[i]))
            for i in range(len(scores))
        ],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    out = []
    for idx, score in ranked:
        doc = bm25_docs[idx]
        out.append(
            {
                "id": doc.get("id", idx),
                "score": score,
                "q": doc.get("question"),
                "a": doc.get("answer"),
                "lang": doc.get("lang", "en"),
                "tags": doc.get("tags", []),
            }
        )
    return out
