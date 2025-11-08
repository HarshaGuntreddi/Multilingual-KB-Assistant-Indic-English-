from typing import List, Dict, Any, Optional
import json
import hashlib

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
import redis

from config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    REDIS_URL,
    log,
)
from embeddings import get_model


def get_qdrant() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def ensure_collection():
    client = get_qdrant()
    dim = get_model().get_sentence_embedding_dimension()

    try:
        existing = client.get_collection(QDRANT_COLLECTION)
        if existing.vectors_count == 0:
            log(f"collection {QDRANT_COLLECTION} exists (empty or new)")
        return
    except Exception:
        pass

    log(f"creating qdrant collection {QDRANT_COLLECTION} with dim={dim}")
    client.recreate_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=qmodels.VectorParams(size=dim, distance=qmodels.Distance.COSINE),
    )


def upsert_points(points: List[Dict[str, Any]]):
    if not points:
        return
    client = get_qdrant()
    q_points = []
    for p in points:
        q_points.append(
            qmodels.PointStruct(
                id=p["id"],
                vector=p["vector"],
                payload={
                    "q": p.get("q"),
                    "a": p.get("a"),
                    "lang": p.get("lang"),
                    "tags": p.get("tags") or [],
                },
            )
        )
    client.upsert(collection_name=QDRANT_COLLECTION, points=q_points)
    log(f"upserted {len(points)} points into {QDRANT_COLLECTION}")


def search_vector(vector: List[float], limit: int = 5):
    client = get_qdrant()
    res = client.search(
        collection_name=QDRANT_COLLECTION,
        query_vector=vector,
        limit=limit,
        with_payload=True,
    )
    out = []
    for r in res:
        out.append(
            {
                "id": r.id,
                "score": float(r.score),
                "q": r.payload.get("q"),
                "a": r.payload.get("a"),
                "lang": r.payload.get("lang"),
                "tags": r.payload.get("tags", []),
            }
        )
    return out


# redis cache

_redis_client: Optional[redis.Redis] = None


def get_redis() -> Optional[redis.Redis]:
    global _redis_client
    if _redis_client is None:
        try:
            _redis_client = redis.from_url(REDIS_URL)
            _redis_client.ping()
            log("redis connected")
        except Exception:
            log("redis not available, running without cache")
            _redis_client = None
    return _redis_client


def _key_for_query(q: str) -> str:
    h = hashlib.sha256(q.encode("utf-8")).hexdigest()
    return f"kb:answer:{h}"


def cache_get(q: str) -> Optional[Dict[str, Any]]:
    r = get_redis()
    if r is None:
        return None
    raw = r.get(_key_for_query(q))
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def cache_set(q: str, value: Dict[str, Any], ttl: int = 300):
    r = get_redis()
    if r is None:
        return
    try:
        r.setex(_key_for_query(q), ttl, json.dumps(value))
    except Exception:
        pass
