"""Batched embedding backends with a persistent, workspace-scoped vector cache."""
import hashlib
import math
import threading
from functools import lru_cache
import httpx

BATCH_SIZE = 32


@lru_cache(maxsize=1)
def get_encoder(model):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model, trust_remote_code=False)


def unit_vector(values):
    if not isinstance(values, (list, tuple)) or not values or len(values) > 8192:
        raise ValueError("Invalid embedding dimensions")
    result = [float(v) for v in values]
    length = math.sqrt(sum(v * v for v in result))
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Non-finite or empty embedding")
    return [v / length for v in result]


def encode(texts, settings, *, query=False):
    if settings.embedding_backend == "ollama":
        # Nomic retrieval models distinguish search queries from passages.
        if settings.embedding_model.split(":")[0] == "nomic-embed-text":
            prefix = "search_query: " if query else "search_document: "
            texts = [prefix + text for text in texts]
        with httpx.Client(timeout=httpx.Timeout(90, connect=4), follow_redirects=False,
                          trust_env=False) as client:
            response = client.post(settings.ollama_base_url + "/api/embed",
                                   json={"model": settings.embedding_model, "input": texts})
            response.raise_for_status()
            vectors = response.json()["embeddings"]
    elif settings.embedding_backend == "sentence-transformers":
        model = get_encoder(settings.embedding_model)
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False,
                               batch_size=BATCH_SIZE).tolist()
    else:
        raise ValueError("Unknown embedding backend")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise ValueError("Embedding response length mismatch")
    return [unit_vector(vector) for vector in vectors]


class EmbeddingIndex:
    def __init__(self, store, settings):
        self.store = store
        self.settings = settings
        provider = settings.ollama_base_url if settings.embedding_backend == "ollama" else "local"
        self.key = hashlib.sha256(
            f"v1|{settings.embedding_backend}|{provider}|{settings.embedding_model}".encode()
        ).hexdigest()
        self.lock = threading.Lock()

    def similarities(self, workspace, question, chunks):
        if not chunks:
            return []
        with self.lock:
            query = encode([question], self.settings, query=True)[0]
            cache = self.store.get_embeddings(workspace, self.key)
            missing = [c for c in chunks if c["id"] not in cache or cache[c["id"]][0] != c["document_id"] or len(cache[c["id"]][1]) != len(query)]
            for offset in range(0, len(missing), BATCH_SIZE):
                batch = missing[offset:offset+BATCH_SIZE]
                vectors = encode([c["text"] for c in batch], self.settings)
                if any(len(v) != len(query) for v in vectors):
                    raise ValueError("Embedding dimensions changed")
                self.store.save_embeddings(workspace, self.key, zip(batch, vectors))
                cache.update({c["id"]: (c["document_id"], v) for c, v in zip(batch, vectors)})
            return [sum(a * b for a, b in zip(query, cache[c["id"]][1])) for c in chunks]
