"""Sparse BM25 retrieval; optional dense semantic reranking via sentence-transformers."""
import math
import re
from collections import Counter
from functools import lru_cache

STOP = set("a an the is are was were be been being to of in on at by for from and or but if it its this that these those with as what which who when where why how can could should would do does did has have had tell me about please explain list give describe any some".split())


def tokens(value):
    return [t for t in re.findall(r"[^\W_]+", value.lower(), re.UNICODE) if t not in STOP]


@lru_cache(maxsize=1)
def get_encoder(model):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model, trust_remote_code=False)


def retrieve(question, chunks, top_k=5, embedding_model=""):
    q = set(tokens(question))
    if not q or not chunks:
        return []
    counts = [Counter(tokens(c["text"])) for c in chunks]
    df = Counter(word for counter in counts for word in q if word in counter)
    lengths = [sum(c.values()) for c in counts]
    avg = max(sum(lengths) / len(lengths), 1)
    lexical = []
    for counter, length in zip(counts, lengths):
        score = 0.0
        for word in q:
            tf = counter[word]
            if tf:
                idf = math.log(1 + (len(counts) - df[word] + .5) / (df[word] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / avg))
        coverage = len(q.intersection(counter)) / len(q)
        lexical.append(score * (.5 + .5 * coverage))
    maximum = max(lexical, default=0)
    if embedding_model:
        model = get_encoder(embedding_model)
        vectors = model.encode([question] + [c["text"] for c in chunks],
                               normalize_embeddings=True, show_progress_bar=False)
        semantic = [float(vector @ vectors[0]) for vector in vectors[1:]]
    else:
        semantic = [0.0] * len(chunks)
    results = []
    for c, score, similarity in zip(chunks, lexical, semantic):
        if not score and (not embedding_model or similarity < .42):
            continue
        normalized = score / maximum if maximum else 0.0
        rank = .55 * max(0.0, similarity) + .45 * normalized if embedding_model else normalized
        results.append({**c, "score": round(rank, 4)})
    results.sort(key=lambda c: (-c["score"], c["id"]))
    # Avoid redundant overlapping passages from the same document.
    selected = []
    for c in results:
        if any(c["document_id"] == s["document_id"] and c["page"] == s["page"]
               and abs(c["ordinal"] - s["ordinal"]) <= 1 for s in selected):
            continue
        selected.append(c)
        if len(selected) == top_k:
            break
    return selected
