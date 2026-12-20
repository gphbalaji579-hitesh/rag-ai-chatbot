"""Model-free document-aware answer plans for structured, multi-part and summary questions.

Every returned passage is a verbatim excerpt of indexed text with original chunk
references. Heuristics identify common document structures, not subject-specific facts.
"""
import re
import math
from collections import defaultdict, Counter
from dataclasses import dataclass
from .retrieval import tokens, evidence_matches

# Synonyms describe question intents, not particular academic subjects.
ASPECTS = {
    "Definition": ("definition", "meaning"),
    "Sources": ("sources", "origins"),
    "Classification": ("classification", "categories", "types", "classes", "categorization", "categorisation"),
    "Characteristics": ("characteristics", "characterization", "characterisation", "features", "properties", "composition", "constituents"),
    "Advantages": ("advantages", "benefits", "strengths"),
    "Disadvantages": ("disadvantages", "drawbacks", "limitations", "weaknesses"),
    "Applications": ("applications", "uses", "use cases", "examples"),
    "Causes": ("causes", "reasons", "drivers"),
    "Effects": ("effects", "impacts", "consequences"),
    "Process": ("process", "procedure", "steps", "working", "working principle", "methodology"),
    "Components": ("components", "parts", "elements", "architecture"),
    "Challenges": ("challenges", "issues", "problems"),
    "Objectives": ("objectives", "goals", "purpose"),
}
ALIASES = {alias: label for label, aliases in ASPECTS.items() for alias in aliases}
TERMINATORS = ("conclusion", "summary", "exam note", "references", "bibliography",
               "source", "paper", "answer", "further reading", "note")
LABELS = "|".join(re.escape(x) for x in sorted((*ALIASES, *TERMINATORS), key=len, reverse=True))
# Typical labels in PDF text: "Sources. • ...", "Classification by equipment: ...".
HEADING = re.compile(
    r"(?:^|(?<=[.!?;])\s+|(?<=\n)\s*)(?:#{1,6}[ \t]+)?(?P<label>" + LABELS + r")"
    r"(?:[ \t]+(?:by|of|for)[ \t]+[^.!?:\n]{1,55})?[ \t]*(?:[:.]\s+|\n+)", re.I
)
TOPIC_HEADING = re.compile(r"(?m)^[ \t]*#{1,3}[ \t]+([^\n]+)[ \t]*$")
QUESTION_HEADING = re.compile(
    r"(?:^|(?<=\s))(?:\d{1,3}[.)]\s+|(?:question|q)\s*\d*\s*[:.)]\s*)"
    r"(?P<title>(?:define|explain|describe|discuss|compare|classify|list|what|how|why|state|outline|differentiate|illustrate)\b.{3,330}?)"
    r"(?=\s+(?:paper|source|answer)\s*:|\s+definition\.)", re.I | re.S
)
FOOTER = re.compile(r"\s+(?:VTU syllabus\s*•|Copyright\s+©|All rights reserved\b|Page \d+ of \d+\s*$)", re.I)
SPLIT_ASPECTS = re.compile(r"\s*(?:,|;|\band\b|&)\s*", re.I)


@dataclass
class Region:
    text: str
    chunks: list
    spans: list

    def covering(self, start, end):
        # Original chunks may overlap. Pick a minimal set covering the whole excerpt.
        selected = []
        cursor = start
        while cursor < end:
            choices = [(b, c) for a, b, c in self.spans if a <= cursor < b]
            if not choices:
                # A join-space between non-overlapping chunks is not document content.
                cursor += 1
                continue
            stop, c = max(choices, key=lambda item: item[0])
            selected.append(c)
            cursor = stop
        return selected


def merge_region(chunks):
    text, spans = "", []
    previous_page = object()
    for chunk in chunks:
        incoming = chunk["text"].strip()
        matches = list(re.finditer(r"\S+", incoming))
        if not matches:
            continue
        existing = list(re.finditer(r"\S+", text))
        overlap = 0
        for n in range(min(35, len(existing), len(matches)) if previous_page == chunk["page"] else 0, 0, -1):
            if [m.group() for m in existing[-n:]] == [m.group() for m in matches[:n]]:
                overlap = n
                break
        if overlap:
            start = existing[-overlap].start()
            text += incoming[matches[overlap-1].end():]
        else:
            if text:
                text += "\n"
            start = len(text)
            text += incoming
        spans.append((start, len(text), chunk))
        previous_page = chunk["page"]
    return Region(text, chunks, spans)


def regions(chunks):
    by_page = defaultdict(list)
    by_doc = defaultdict(list)
    for c in chunks:
        by_page[(c["document_id"], c["page"])].append(c)
        if c["page"] is not None:
            by_doc[c["document_id"]].append(c)
    for (_, page), group in by_page.items():
        ordered = sorted(group, key=lambda c: c["ordinal"])
        if page is None:
            for i in range(0, len(ordered), 3):
                yield merge_region(ordered[max(0, i-1):i+4])
        else:
            for i in range(0, len(ordered), 6):
                yield merge_region(ordered[max(0, i-1):i+6])
    # Bridge adjacent PDF page boundaries without losing page-specific citations.
    for group in by_doc.values():
        ordered = sorted(group,key=lambda c:c["ordinal"])
        for i in range(1,len(ordered)):
            if ordered[i]["page"] == ordered[i-1]["page"] + 1:
                yield merge_region(ordered[max(0,i-2):i+2])


def aspect_list(text, *, named_topics=False):
    parts = [p.strip(" .?!") for p in SPLIT_ASPECTS.split(text) if p.strip(" .?!")]
    labels = []
    for part in parts:
        part = re.sub(r"^(?:its|their|the|also|explain|describe|list|discuss|state|give)\s+", "", part, flags=re.I)
        label = ALIASES.get(part.casefold())
        if label is None:
            # Explicit multi-part definition questions can request named concepts
            # as well as general facets. Require concise literal topic phrases.
            if not named_topics or len(parts) < 2 or not 1 <= len(tokens(part)) <= 6 or len(part) > 80:
                return []
            label = part[:1].upper() + part[1:]
        if label not in labels:
            labels.append(label)
    return labels


def parse_aspects(question):
    q = question.strip(" .?!")
    first = re.match(
        r"^(?:define|what (?:is|are))\s+(.+?)\s+(?:and|then)\s+"
        r"(?:(?:explain|describe|discuss|list|state|outline|mention|give)\s+)?(?:its|their|the)\s+(.+)$", q, re.I)
    if first:
        labels = aspect_list(first[2], named_topics=True)
        if labels:
            return first[1], list(dict.fromkeys(["Definition", *labels]))
    second = re.match(
        r"^(?:what (?:is|are)|explain|describe|discuss|list|state|outline|mention|give)\s+"
        r"(?:the\s+)?(.+?)\s+(?:of|for)\s+(.+)$", q, re.I)
    if second:
        labels = aspect_list(second[1])
        if labels:
            return second[2], labels
    colon = re.match(r"^(.+?):\s*(.+)$", q)
    if colon:
        labels = aspect_list(colon[2])
        if labels:
            return colon[1], labels
    definition = re.match(r"^(?:define|what (?:is|are))\s+(.+)$", q, re.I)
    if definition and len(tokens(definition[1])) <= 5:
        return definition[1], ["Definition"]
    return None


def trim_excerpt(text, start, end, max_words=330):
    # Keep exact source spans for citations; avoid file footers and long tails.
    footer = FOOTER.search(text, start, end)
    if footer:
        end = footer.start()
    snippet = text[start:end]
    leading = len(snippet) - len(snippet.lstrip())
    start += leading
    snippet = snippet.lstrip()
    match = list(re.finditer(r"\S+", snippet))
    if len(match) > max_words:
        end = start + match[max_words-1].end()
        last_stop = max(text.rfind(".", start, end), text.rfind("!", start, end), text.rfind("?", start, end))
        if last_stop > start + 80:
            end = last_stop + 1
    while end > start and text[end-1].isspace():
        end -= 1
    return start, end


def excerpt(region, start, end, score):
    start, end = trim_excerpt(region.text, start, end)
    if end <= start:
        return None
    text = region.text[start:end]
    if len(tokens(text)) < 4 or text.endswith("?"):
        return None
    chunks = [{**c, "score": round(min(1., score), 4)} for c in region.covering(start, end)]
    if not chunks:
        return None
    return text, chunks


def render_plan(sections, strategy):
    """Stable citations span exactly the original passage chunks actually displayed."""
    sources, indices, lines = [], {}, []
    missing = []
    for label, passage in sections:
        if passage is None:
            missing.append(label)
            lines.append(f"{label}\nNot found in the selected documents.")
            continue
        text, supporting = passage
        new_sources = {c["id"] for c in supporting if c["id"] not in indices}
        if len(sources) + len(new_sources) > 16:
            missing.append(label)
            lines.append(f"{label}\nNot enough evidence within the source limit.")
            continue
        evidence_ids = []
        for chunk in supporting:
            cid = chunk["id"]
            if cid not in indices:
                sources.append(chunk)
                indices[cid] = len(sources)
            evidence_ids.append(indices[cid])
        cleaned = text.replace(" • ", "\n• ")
        citations = " ".join(f"[{i}]" for i in dict.fromkeys(evidence_ids))
        lines.append(f"{label}\n{cleaned} {citations}" if label else f"{cleaned} {citations}")
    if not sources or len(missing) == len(sections):
        return None
    return {"answer":"\n\n".join(lines), "sources": sources, "strategy": strategy,
            "warning": ("Partial answer: evidence was not found for " + ", ".join(missing) + ".") if missing else None}


def aspect_plan(question, all_regions):
    parsed = parse_aspects(question)
    if not parsed:
        return None
    subject, labels = parsed
    subject_tokens = set(tokens(subject))
    if not subject_tokens:
        return None
    best = {}
    requested = set(labels)
    qterms = set(tokens(question))
    for region in all_regions:
        if not evidence_matches(subject_tokens, region.text):
            continue
        headers = list(HEADING.finditer(region.text))
        topic_markers = []
        for marker in TOPIC_HEADING.finditer(region.text):
            heading_text = marker[1].strip().casefold().rstrip(":")
            if heading_text not in ALIASES and not any(
                    heading_text.startswith(alias+" of ") or heading_text.startswith(alias+" by ")
                    for alias in ALIASES):
                topic_markers.append(marker)
        present = {ALIASES.get(h["label"].casefold()) for h in headers}
        # A region covering several requested headings is preferred to an isolated
        # mention of one facet. Exact question-title matches receive a strong boost.
        query_pattern = r"\s+".join(re.escape(w) for w in question.strip(" .?!").split())
        exact_match = re.search(query_pattern, region.text, re.I) if query_pattern else None
        exact = exact_match is not None
        support = .45 + .08 * len(present.intersection(requested)) + (.25 if exact else 0) - (.02 if len({c["page"] for c in region.chunks}) > 1 else 0)
        for i, h in enumerate(headers):
            label = ALIASES.get(h["label"].casefold())
            if label not in requested:
                continue
            # A wrapped sentence ending in "and characteristics." is not a heading.
            prefix = region.text[:h.start()].rstrip()
            if re.search(r"(?:\b(?:and|or)|,)\s*$", prefix, re.I):
                continue
            # If the actual question heading occurs in this region, preceding
            # table-of-contents entries cannot be its answer.
            if exact_match and h.start() < exact_match.end():
                continue
            end = headers[i+1].start() if i+1 < len(headers) else len(region.text)
            next_topic = next((m for m in topic_markers if m.start() > h.start()), None)
            if next_topic:
                end = min(end, next_topic.start())
            prior_topic = next((m for m in reversed(topic_markers) if m.start() < h.start()), None)
            if prior_topic and not evidence_matches(subject_tokens, prior_topic[1]):
                # A general document title is fine if the section itself names the subject;
                # a section under a different topic is not evidence about this one.
                if not evidence_matches(subject_tokens, region.text[h.end():end]):
                    continue
            text = region.text[h.end():end]
            if not exact and not evidence_matches(subject_tokens, text) and not (
                prior_topic and evidence_matches(subject_tokens, prior_topic[1])
            ) and not evidence_matches(subject_tokens, region.text[max(0,h.start()-1500):h.start()]):
                continue
            # Reject empty/question headings and bibliography/table-of-contents entries.
            if (not text.strip() or len(tokens(text)) < 5 or text.strip().endswith("?")
                    or re.search(r"\b(?:table of contents|question map|question topic|session / question)\b",text,re.I)):
                continue
            if label == "Definition" and re.search(r"\b(?:is|are) (?:very )?(?:important|essential|crucial|discussed)\b",text,re.I):
                continue
            score = support + (.07 if evidence_matches(subject_tokens, text) else 0)
            # Require a genuine definition predicate for the definition facet.
            if label == "Definition" and not re.search(r"\b(?:is|are|means?|refers? to|defined as|involves?|consists?|represents?)\b", text, re.I):
                continue
            if label not in best or score > best[label][0]:
                passage = excerpt(region, h.end(), end, score)
                if passage:
                    best[label] = (score, passage)
        # Also find sentences that explicitly mention both topic and the requested
        # aspect, so documents need not have textbook-style headings.
        for sentence in re.finditer(r"[^.!?]+(?:[.!?]|$)", region.text):
            text = sentence.group().strip()
            if not text or text.endswith("?"):
                continue
            sentence_tokens = tokens(text)
            words = set(sentence_tokens)
            for label in labels:
                if label not in ASPECTS:
                    # An explicitly requested named concept may have its own
                    # definition sentence without repeating the parent subject.
                    # Require an exact token prefix and a definition predicate;
                    # the surrounding region must still match the parent topic.
                    phrase = tokens(label)
                    qualifies = (sentence_tokens[:len(phrase)] == phrase and
                        bool(re.match(r"^" + r"\s+".join(re.escape(w) for w in label.split()) +
                                      r"\s+(?:is|are|means?|refers? to|involves?|requires?|describes?|represents?)\b",
                                      text, re.I)))
                elif not evidence_matches(subject_tokens, text):
                    continue
                elif label == "Definition":
                    qualifies = bool(re.search(r"\b(?:is|are|means?|refers? to|defined as|involves?|consists?|represents?|combines?)\b", text,re.I))
                    if re.search(r"\b(?:is|are) (?:very )?(?:important|essential|crucial|discussed)\b",text,re.I):
                        qualifies = False
                else:
                    qualifies = any(set(tokens(alias)) <= words for alias in ASPECTS[label] if tokens(alias))
                if not qualifies or (len(sentence_tokens) if label == 'Definition' else len(words)) < 5:
                    continue
                # Headed sections carry more context than one matching sentence.
                score = .30 + .05 * len(qterms.intersection(words)) + (.05 if exact else 0)
                if label not in best or score > best[label][0]:
                    passage = excerpt(region, sentence.start(), sentence.end(), score)
                    if passage:
                        best[label] = (score, passage)
    # For a one-part question retain the normal lexical/semantic answer path if
    # no explicit section was found. For multi-part questions return honest partial answers.
    return render_plan([(label, best[label][1] if label in best else None) for label in labels], "aspect-search")


def question_section_plan(question, all_regions):
    query = set(tokens(question))
    if len(query) < 2:
        return None
    best = None
    for region in all_regions:
        headings = list(QUESTION_HEADING.finditer(region.text))
        for i, h in enumerate(headings):
            title = set(tokens(h["title"]))
            if not title or len(query.intersection(title)) / len(query) < .85:
                continue
            precision = len(query.intersection(title)) / len(title)
            if precision < .65:
                continue
            end = headings[i+1].start() if i+1 < len(headings) else len(region.text)
            start = h.end()
            tail = region.text[start:end]
            # Skip explicit answer metadata in common study guides, but preserve evidence.
            definition = re.search(r"\b(?:Answer\s*:|Definition\s*\.)\s*", tail, re.I)
            if definition:
                start += definition.end()
            else:
                metadata = re.match(r"\s*(?:Paper:.*?\s+)?Source:.*?\bp(?:p)?\.\s*\d+(?:\s*[-–]\s*\d+)?\.\s+", tail, re.I)
                if metadata:
                    start += metadata.end()
            score = .65 + .35 * precision
            passage = excerpt(region, start, end, score)
            if passage and (best is None or score > best[0]):
                best = (score, passage)
    return render_plan([("Matched answer section",best[1])], "question-heading") if best else None


def summary_plan(question, all_regions, top_k):
    # A broad summary is allowed only on explicit overview requests, not on an
    # arbitrary out-of-scope factual question.
    if not re.fullmatch(r"\s*(?:(?:please\s+)?(?:summari[sz]e|give (?:me )?(?:a )?summary of|provide (?:an )?overview of)\s*(?:the |this |these |selected |my ){0,2}(?:document[s]?|file[s]?|notes?|text)|(?:summari[sz]e|summary|overview))\s*[?!.]?\s*",question,re.I):
        return None
    by_doc = defaultdict(list)
    for region in all_regions:
        if region.chunks:
            by_doc[region.chunks[0]["document_id"]].append(region)
    ranked_by_doc = []
    for items in by_doc.values():
        corpus = Counter(tokens(" ".join(region.text for region in items)))
        choices = []
        for region in items:
            for m in re.finditer(r"[^.!?]+[.!]",region.text):
                text = m.group().strip()
                words = set(tokens(text))
                if not 9 <= len(words) <= 65:
                    continue
                if re.search(r"\b(?:valuation scheme|question paper|exam note|marks|copyright|bibliography|table of contents|source basis)\b", text, re.I):
                    continue
                if not re.search(r"\b(?:is|are|uses?|includes?|means?|can|provides?|describes?|measures?|combines?|requires?|contains?|reduces?|increases?|occurs?)\b",text,re.I):
                    continue
                score = sum(math.log1p(corpus[w]) for w in words) / math.sqrt(len(words))
                passage = excerpt(region,m.start(),m.end(),.7)
                if passage:
                    choices.append((score, words, passage))
        ranked_by_doc.append((items[0].chunks[0]["name"],sorted(choices,key=lambda x:-x[0])))
    # Round-robin across selected documents, avoiding near-duplicate sentences.
    sections, used = [], []
    desired = min(max(top_k, 3), 8)
    while len(sections) < desired:
        added = False
        for name, choices in ranked_by_doc:
            while choices:
                _, words, passage = choices.pop(0)
                if any(len(words & old) / len(words | old) > .55 for old in used):
                    continue
                used.append(words)
                sections.append((name, passage))
                added = True
                break
            if len(sections) >= desired:
                break
        if not added:
            break
    return render_plan(sections, "extractive-overview")



def comparison_plan(question, all_regions):
    match = re.match(r"^(?:compare|differentiate(?: between)?|(?:what (?:is|are) )?(?:the )?differences? between)\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+(.+?)[.?!]?$", question.strip(), re.I)
    if not match:
        return None
    left, right = match[1].strip(), match[2].strip()
    # "supervised and unsupervised learning" shares a trailing noun.
    if len(left.split()) == 1 and len(right.split()) == 2 and right.split()[-1].casefold() in {
            "learning","energy","system","systems","network","networks","method","methods","model","models"}:
        left += " " + right.split()[-1]
    sections = []
    for subject in (left,right):
        terms = set(tokens(subject))
        candidate = None
        for region in all_regions:
            for sentence in re.finditer(r"[^.!?]+(?:[.!?]|$)", region.text):
                text = sentence.group().strip()
                if text.endswith("?") or not evidence_matches(terms,text) or len(tokens(text)) < 4:
                    continue
                # Prefer definitions and sentences naming only the subject being described.
                score = .6 if re.search(r"\b(?:is|are|means?|refers? to|uses?|requires?|involves?)\b",text,re.I) else .4
                if candidate is None or score > candidate[0]:
                    item = excerpt(region,sentence.start(),sentence.end(),score)
                    if item:
                        candidate = (score,item)
        sections.append((subject,candidate[1] if candidate else None))
    return render_plan(sections,"comparison-evidence")


def followup_facet(question, previous_topic):
    parsed = parse_aspects(previous_topic or "")
    if not parsed:
        return None
    match = re.match(r"^(?:(?:what (?:is|are|about)|explain|describe|list|give|discuss)\s+)?(?:its|their)\s+(.+?)[.?!]?$",question.strip(),re.I)
    if not match:
        return None
    labels = aspect_list(match[1])
    if not labels:
        return None
    subject = parsed[0]
    return "Explain the " + ", ".join(ASPECTS[label][0] for label in labels) + " of " + subject


def plan_answer(question, chunks, top_k=5):
    all_regions = list(regions(chunks))
    comparison = comparison_plan(question,all_regions)
    if comparison:
        return comparison
    parsed = parse_aspects(question)
    # Multi-part questions first. Textbook answer pages often spread evidence
    # across adjacent chunks, which the original strict sentence filter missed.
    if parsed and len(parsed[1]) > 1:
        plan = aspect_plan(question,all_regions)
        if plan and not plan["warning"]:
            return plan
        return plan or question_section_plan(question,all_regions)
    heading = question_section_plan(question,all_regions)
    if heading:
        return heading
    return aspect_plan(question,all_regions) or summary_plan(question,all_regions,top_k)
