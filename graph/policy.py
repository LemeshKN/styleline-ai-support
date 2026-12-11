from typing import Literal

from graph.state import TicketState
from graph.policy_config import (
    INTENT_CONFIDENCE_THRESHOLD,
    INTENT_CONFIDENCE_SEVERE_THRESHOLD,
    RETRIEVAL_SCORE_THRESHOLD,
    RETRIEVAL_SCORE_SEVERE_THRESHOLD,
    ALWAYS_PAUSE_INTENTS,
    HIGH_PRIORITY_VALUE,
    NEGATIVE_SENTIMENT_VALUE,
)

Decision = Literal["auto_send", "pause_for_human", "escalate_senior"]


def decide(state: TicketState) -> Decision:
    decision, _reason = decide_with_reason(state)
    return decision


def decide_with_reason(state: TicketState) -> tuple[Decision, str]:
    intent = state.get("intent", "")
    intent_confidence = state.get("intent_confidence", 0.0)
    priority = state.get("priority", "")
    sentiment = state.get("sentiment", "")
    retrieval_score = state.get("retrieval_top_score", 0.0)

    if intent in ALWAYS_PAUSE_INTENTS:
        return ("pause_for_human", f"Category '{intent}' always requires human review")

    if (intent_confidence < INTENT_CONFIDENCE_SEVERE_THRESHOLD
            and retrieval_score < RETRIEVAL_SCORE_SEVERE_THRESHOLD):
        return ("escalate_senior", (
            f"Intent confidence ({intent_confidence:.2%}) and "
            f"retrieval score ({retrieval_score:.3f}) are both far below threshold"
        ))

    if intent_confidence < INTENT_CONFIDENCE_THRESHOLD:
        return ("pause_for_human", (
            f"Intent confidence ({intent_confidence:.2%}) is below "
            f"the {INTENT_CONFIDENCE_THRESHOLD:.0%} threshold"
        ))

    if priority == HIGH_PRIORITY_VALUE and sentiment == NEGATIVE_SENTIMENT_VALUE:
        return ("pause_for_human", "High-priority ticket with negative customer sentiment")

    if retrieval_score < RETRIEVAL_SCORE_THRESHOLD:
        return ("pause_for_human", (
            f"FAQ retrieval score ({retrieval_score:.3f}) is below "
            f"the {RETRIEVAL_SCORE_THRESHOLD:.2f} threshold"
        ))

    return ("auto_send", "No escalation rule triggered")