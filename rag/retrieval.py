"""Evidence-gated BM25 and optional cosine hybrid ranking."""
import math
import re
import unicodedata
from collections import Counter

STOP = set("""a an the is are was were be been being to of in on at by for from
and or but if it its this that these those with as what which who when where why how
can could should would do does did has have had tell me about please explain list
give describe any some define definition meaning more further details elaborate
summarize summarise summary overview discuss outline illustrate mention state
they them their he she him her us we you your our""".split())


def tokens(value):
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = re.sub(r"\b(?:e[\s‐‑‒–—-]*waste|electronic waste|electrical and electronic waste)\b", "ewaste", normalized)
    words = re.findall(r"[^\W_]+", normalized, re.UNICODE)
    # Conservative plural normalization (e.g. documents -> document).
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w
            for w in words if w not in STOP]


def evidence_matches(query, text):
    """Require both terms for a two- or three-term query, or majority coverage for longer queries.

    A short window prevents two unrelated terms far apart in one chunk from being
    mistaken for evidence about a compound topic.
    """
    terms = set(query)
    if not terms:
        return False
    needed = len(terms) if len(terms) <= 3 else max(2, math.ceil(len(terms) * .55))
    words = tokens(text)
    if len(terms.intersection(words)) < needed:
        return False
    if len(terms) == 1:
        return True
    window = 16 if len(terms) <= 2 else 40
    hits = Counter()
    for i, word in enumerate(words):
        if word in terms:
            hits[word] += 1
        if i >= window:
            old = words[i - window]
            if old in hits:
                hits[old] -= 1
                if hits[old] <= 0:
                    del hits[old]
        if len(hits) >= needed:
            return True
    return False


def retrieve(question, chunks, top_k=5, *, similarities=None, semantic_threshold=.53):
    """Rank only evidence-bearing chunks; dense-only hits need an absolute threshold."""
    q = set(tokens(question))
    if not q or not chunks:
        return []
    if similarities is not None and len(similarities) != len(chunks):
        raise ValueError("Embedding count mismatch")
    counts = [Counter(tokens(c["text"])) for c in chunks]
    df = Counter(word for counter in counts for word in q if word in counter)
    lengths = [sum(c.values()) for c in counts]
    avg = max(sum(lengths) / len(lengths), 1)
    lexical = []
    for chunk, counter, length in zip(chunks, counts, lengths):
        if not evidence_matches(q, chunk["text"]):
            lexical.append(0.0)
            continue
        score = 0.0
        for word in q:
            tf = counter[word]
            if tf:
                idf = math.log(1 + (len(counts) - df[word] + .5) / (df[word] + .5))
                score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * length / avg))
        lexical.append(score * len(q.intersection(counter)) / len(q))
    maximum = max(lexical, default=0.0)
    results = []
    for i, (chunk, score) in enumerate(zip(chunks, lexical)):
        similarity = similarities[i] if similarities is not None else 0.0
        if not score and (similarities is None or similarity < semantic_threshold):
            continue
        normalized = score / maximum if maximum else 0.0
        rank = (.6 * max(0.0, similarity) + .4 * normalized) if similarities is not None else normalized
        results.append({**chunk, "score": round(rank, 4)})
    results.sort(key=lambda c: (-c["score"], c["id"]))
    selected = []
    for candidate in results:
        if selected and candidate["score"] < selected[0]["score"] * .55:
            # Do not fill top-K with irrelevant trailing passages.
            break
        if any(candidate["document_id"] == s["document_id"]
               and candidate["page"] == s["page"]
               and abs(candidate["ordinal"] - s["ordinal"]) <= 1 for s in selected):
            continue
        selected.append(candidate)
        if len(selected) == top_k:
            break
    return selected
