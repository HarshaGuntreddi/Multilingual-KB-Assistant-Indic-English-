# simple ingest script
# reads faqs.example.json
# normalizes + embeds + pushes to qdrant

import json

from indic_normalizer import normalize
from embeddings import embed_batch
from store import ensure_collection, upsert_points
from config import log


def load_faqs(path: str = "faqs.example.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def run():
    ensure_collection()
    faqs = load_faqs()
    texts = []
    for row in faqs:
        q = row.get("question", "")
        a = row.get("answer", "")
        lang = row.get("lang", "en")
        full = normalize(q + " " + a, lang)
        texts.append(full)

    vectors = embed_batch(texts)

    points = []
    for row, vec in zip(faqs, vectors):
        pid = row.get("id") or row.get("question")[:64]
        points.append(
            {
                "id": str(pid),
                "q": row.get("question"),
                "a": row.get("answer"),
                "lang": row.get("lang", "en"),
                "tags": row.get("tags", []),
                "vector": vec,
            }
        )
    upsert_points(points)
    log("ingest done")


if __name__ == "__main__":
    run()
