import os
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "kb_faqs")

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")

BM25_MIN_SCORE = float(os.getenv("BM25_MIN_SCORE", "0.0"))

APP_DEBUG = os.getenv("APP_DEBUG", "true").lower() == "true"


def log(s: str):
    if APP_DEBUG:
        print(s, flush=True)
