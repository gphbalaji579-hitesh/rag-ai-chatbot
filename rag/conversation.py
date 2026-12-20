"""Resolve explicit follow-ups using the current chat's topic, not prior answers."""
import re

FOLLOWUP = re.compile(
    r"^(?:(?:and|what|which|why|how|is|are|can|could|does|do|did|was|were|about)\s+){0,5}(?:it|its|they|them|their|this|that|these|those|the same)\b"
    r"|^(?:and\s+)?(?:why\??$|how\??$|examples?\??$|(?:give|show|list|provide)\s+(?:me\s+)?(?:some\s+)?examples?\??$"
    r"|(?:explain|elaborate|tell me)\s+(?:more|further)\b|advantages\??$|disadvantages\??$|benefits\??$)",
    re.I,
)


def resolve_question(question, previous_topic=None):
    """Carry a capped original topic forward only when the phrasing is referential."""
    question = question.strip()
    previous_topic = (previous_topic or "").strip()
    if previous_topic and FOLLOWUP.search(question):
        # Keep the original topic stable across consecutive follow-ups.
        topic = previous_topic[:1000]
        retrieval_query = f"{topic} {question}"
        # Preserve both the actual follow-up and its explicit antecedent for the LLM.
        model_question = f"Earlier topic: {topic}\nCurrent question: {question}"
        return retrieval_query, model_question, topic, True
    return question, question, question, False
