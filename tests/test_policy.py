from graph.policy import decide
from graph.policy_config import (
    INTENT_CONFIDENCE_THRESHOLD,
    INTENT_CONFIDENCE_SEVERE_THRESHOLD,
    RETRIEVAL_SCORE_THRESHOLD,
    RETRIEVAL_SCORE_SEVERE_THRESHOLD,
)


def make_state(intent="Delivery Issue", intent_confidence=0.90, priority="Medium",
               sentiment="POSITIVE", retrieval_top_score=0.80):
    return {
        "intent": intent, "intent_confidence": intent_confidence,
        "priority": priority, "sentiment": sentiment,
        "retrieval_top_score": retrieval_top_score,
    }


def test_confident_ticket_auto_sends():
    assert decide(make_state()) == "auto_send"


def test_refund_and_return_always_pauses():
    state = make_state(intent="Refund & Return", intent_confidence=0.99,
                        retrieval_top_score=0.99, priority="Low", sentiment="POSITIVE")
    assert decide(state) == "pause_for_human"


def test_payment_issue_always_pauses():
    state = make_state(intent="Payment Issue", intent_confidence=0.99,
                        retrieval_top_score=0.99, priority="Low", sentiment="POSITIVE")
    assert decide(state) == "pause_for_human"


def test_low_intent_confidence_pauses():
    state = make_state(intent_confidence=INTENT_CONFIDENCE_THRESHOLD - 0.01)
    assert decide(state) == "pause_for_human"


def test_high_priority_negative_sentiment_pauses():
    state = make_state(priority="High", sentiment="NEGATIVE")
    assert decide(state) == "pause_for_human"


def test_weak_retrieval_pauses():
    state = make_state(retrieval_top_score=RETRIEVAL_SCORE_THRESHOLD - 0.01)
    assert decide(state) == "pause_for_human"


def test_severe_low_confidence_and_weak_retrieval_escalates_senior():
    state = make_state(intent_confidence=INTENT_CONFIDENCE_SEVERE_THRESHOLD - 0.01,
                        retrieval_top_score=RETRIEVAL_SCORE_SEVERE_THRESHOLD - 0.01)
    assert decide(state) == "escalate_senior"


def test_hard_rule_overrides_otherwise_confident_ticket():
    state = make_state(intent="Refund & Return", intent_confidence=0.01, retrieval_top_score=0.01)
    assert decide(state) == "pause_for_human"


def test_thresholds_are_boundary_inclusive_on_the_safe_side():
    state = make_state(intent_confidence=INTENT_CONFIDENCE_THRESHOLD,
                        retrieval_top_score=RETRIEVAL_SCORE_THRESHOLD)
    assert decide(state) == "auto_send"