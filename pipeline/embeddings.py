"""Content-addressed embedding cache and cosine retrieval."""
import hashlib
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from models import Paper

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def encoder() -> SentenceTransformer:
    """Share the immutable encoder weights across searches."""
    return SentenceTransformer(MODEL)


def rank(query: str, papers: list[Paper], k: int, cache_dir: Path) -> list[tuple[Paper, float]]:
    """Cache normalized float32 vectors and index the current candidate set."""
    if not papers or k <= 0:
        return []
    cache_dir.mkdir(parents=True, exist_ok=True)
    texts = [p.abstract for p in papers] + [query]
    vectors: dict[str, np.ndarray] = {}
    keys = {t: hashlib.sha256((MODEL + "\0" + t).encode()).hexdigest() for t in texts}
    with closing(sqlite3.connect(cache_dir / "embeddings.sqlite3", timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        for t, key in keys.items():
            row = db.execute("SELECT vector FROM vectors WHERE key=?", (key,)).fetchone()
            if row and len(row[0]) == 384 * 4:
                vectors[t] = np.frombuffer(row[0], dtype="<f4")
        missing = [t for t in keys if t not in vectors]
        if missing:
            batch = encoder().encode(missing, normalize_embeddings=True, show_progress_bar=False)
            for t, vector in zip(missing, batch, strict=True):
                vectors[t] = np.asarray(vector, dtype="<f4")
                db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?)", (keys[t], vectors[t].tobytes()))
    matrix = np.stack([vectors[p.abstract] for p in papers])
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    scores, indices = index.search(vectors[query].reshape(1, -1), min(k, len(papers)))
    return [(papers[i], float(score)) for i, score in zip(indices[0], scores[0])]
