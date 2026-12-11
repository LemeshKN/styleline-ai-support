from unittest.mock import patch
from agents.escalation_agent import escalation_agent

def make_state(grounding_supported, intent_confidence=0.95, retrieval_top_score=0.9,
               priority="low", sentiment="neutral", intent="General Inquiry"):
    return {
        "ticket_id": "TEST_001",
        "ticket_text": "test",
        "intent": intent,
        "intent_confidence": intent_confidence,
        "priority": priority,
        "sentiment": sentiment,
        "retrieval_top_score": retrieval_top_score,
        "response": "test reply",
        "grounding_supported": grounding_supported,
        "agent_logs": [],
    }


def test_grounding_failure_forces_pause_even_when_policy_says_auto_send():
    state = make_state(grounding_supported=False)
    with patch("agents.escalation_agent.interrupt") as mock_interrupt:
        mock_interrupt.return_value = {"approved": True}
        result = escalation_agent(state)
    assert result["routing_decision"] == "pause_for_human"
    assert result["escalated"] is True
    mock_interrupt.assert_called_once()


def test_grounding_success_allows_auto_send():
    state = make_state(grounding_supported=True)
    with patch("agents.escalation_agent.interrupt") as mock_interrupt:
        result = escalation_agent(state)
    assert result["routing_decision"] == "auto_send"
    mock_interrupt.assert_not_called()