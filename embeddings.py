from functools import lru_cache
from typing import List

import torch
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, log
from indic_normalizer import normalize


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    log(f"loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    model.eval()
    return model


def embed_text(text: str) -> list:
    if not text:
        return [0.0] * get_model().get_sentence_embedding_dimension()
    model = get_model()
    with torch.no_grad():
        v = model.encode([text], normalize_embeddings=True)[0]
    return v.tolist()


def embed_batch(texts: List[str]) -> List[list]:
    if not texts:
        return []
    model = get_model()
    cleaned = [normalize(t) for t in texts]
    with torch.no_grad():
        vs = model.encode(cleaned, normalize_embeddings=True)
    return [v.tolist() for v in vs]
