from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel

from indic_normalizer import normalize
from embeddings import embed_text
from store import search_vector, cache_get, cache_set, ensure_collection
from bm25_fallback import load_bm25, bm25_search
from config import log


class AskRequest(BaseModel):
    query: str
    lang: Optional[str] = None
    top_k: int = 5
    debug: bool = False


class AskResponse(BaseModel):
    answer: str
    source_id: Optional[str] = None
    strategy: str
    meta: dict


app = FastAPI(title="multilingual-kb-assistant", version="0.1.0")


@app.on_event("startup")
def startup():
    log("boot: ensure qdrant collection")
    try:
        ensure_collection()
    except Exception as e:
        log(f"qdrant init error: {e}")
    log("boot: load bm25 index")
    try:
        load_bm25()
    except Exception as e:
        log(f"bm25 init error: {e}")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest):
    raw_q = body.query or ""
    q = normalize(raw_q, body.lang)

    if not q:
        return AskResponse(
            answer="empty query",
            source_id=None,
            strategy="none",
            meta={},
        )

    # cache
    cached = cache_get(q)
    if cached:
        return AskResponse(
            answer=cached.get("answer", ""),
            source_id=cached.get("source_id"),
            strategy="cache",
            meta=cached.get("meta", {}),
        )

    # vector search
    vec = embed_text(q)
    vec_hits = []
    try:
        vec_hits = search_vector(vec, limit=body.top_k)
    except Exception as e:
        log(f"qdrant search error: {e}")

    picked = None
    if vec_hits:
        picked = max(vec_hits, key=lambda x: x["score"])

    # if vector hit is weak or nothing, bm25 fallback
    bm25_hits = []
    if not picked or picked["score"] < 0.3:
        bm25_hits = bm25_search(q, top_k=body.top_k)
        if bm25_hits:
            picked = max(bm25_hits, key=lambda x: x["score"])
            strategy = "bm25"
        else:
            strategy = "vector" if picked else "none"
    else:
        strategy = "vector"

    if not picked:
        resp = AskResponse(
            answer="no good match in kb yet",
            source_id=None,
            strategy=strategy,
            meta={"vec_results": vec_hits[:3] if body.debug else []},
        )
        cache_set(q, resp.dict())
        return resp

    meta = {
        "q": picked.get("q"),
        "lang": picked.get("lang"),
        "score": picked.get("score"),
    }

    if body.debug:
        meta["vec_results"] = vec_hits
        meta["bm25_results"] = bm25_hits

    resp = AskResponse(
        answer=picked.get("a", ""),
        source_id=str(picked.get("id")),
        strategy=strategy,
        meta=meta,
    )

    cache_set(q, resp.dict())
    return resp
