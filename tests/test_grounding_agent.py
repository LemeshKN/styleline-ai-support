from unittest.mock import patch
from agents.grounding_agent import grounding_agent

FAQ_DOCS = [
    {
        "question": "What is your refund policy?",
        "answer": "Refunds are processed within 5-7 business days after "
                   "we receive the returned item. Refunds are issued to "
                   "the original payment method only.",
    }
]

def make_state(response_text, retrieved_documents=FAQ_DOCS):
    return {
        "response": response_text,
        "retrieved_documents": retrieved_documents,
        "agent_logs": [],
    }


def test_good_reply_is_supported():
    state = make_state(
        "Your refund will be processed within 5-7 business days to your original payment method."
    )
    result = grounding_agent(state)
    assert result["grounding_supported"] is True


def test_bad_reply_is_blocked():
    state = make_state(
        "Your refund will be processed within 24 hours and sent as a gift card, "
        "and you can also call our support line at 1-800-555-0199 for instant approval."
    )
    result = grounding_agent(state)
    assert result["grounding_supported"] is False
    assert len(result["grounding_unsupported_claims"]) > 0


def test_gemini_failure_fails_closed():
    state = make_state("Any reply text here.")
    with patch("agents.grounding_agent.generate_response") as mock_fn:
        mock_fn.side_effect = RuntimeError("simulated API failure")
        result = grounding_agent(state)
    assert result["grounding_supported"] is False
    assert result["agent_logs"][-1]["check_method"] == "fallback_check_failed"


def test_gemini_garbage_fails_closed():
    state = make_state("Any reply text here.")
    with patch("agents.grounding_agent.generate_response") as mock_fn:
        mock_fn.return_value = "I'm not JSON, sorry!"
        result = grounding_agent(state)
    assert result["grounding_supported"] is False


def test_no_faq_context_is_skipped():
    state = make_state("Any reply.", retrieved_documents=[])
    result = grounding_agent(state)
    assert result["grounding_supported"] is True