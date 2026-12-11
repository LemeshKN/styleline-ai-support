
from langgraph.types import interrupt

from graph.state import TicketState
from graph.policy import decide_with_reason


def escalation_agent(state: TicketState) -> TicketState:
    decision, reason = decide_with_reason(state)

    if state.get("grounding_supported") is False and decision == "auto_send":
        decision = "pause_for_human"
        reason = (
            "Grounding check failed: the drafted response contains "
            "claims not supported by the retrieved FAQ text"
        )

    escalated = decision != "auto_send"
    human_review_required = decision in ("pause_for_human", "escalate_senior")

    log_entry = {
        "agent": "Escalation Agent",
        "action": "Evaluated routing policy",
        "routing_decision": decision,
        "escalated": escalated,
        "human_review_required": human_review_required,
        "reason": reason,
    }

    existing_logs = list(state.get("agent_logs", []))
    existing_logs.append(log_entry)

    state["escalated"] = escalated
    state["escalation_reason"] = reason
    state["human_review_required"] = human_review_required
    state["routing_decision"] = decision
    state["agent_logs"] = existing_logs

    if not human_review_required:
        state["status"] = "escalation_completed"
        return state

    review = interrupt({
        "ticket_id": state.get("ticket_id"),
        "ticket_text": state.get("ticket_text"),
        "predicted_category": state.get("intent"),
        "priority": state.get("priority"),
        "retrieval_score": state.get("retrieval_top_score"),
        "suggested_reply": state.get("response"),
        "routing_decision": decision,
        "reason": reason,
    })

    state["human_review"] = review

    existing_logs = list(state.get("agent_logs", []))
    existing_logs.append({
        "agent": "Escalation Agent",
        "action": "Received human review decision",
        "human_review": review,
    })
    state["agent_logs"] = existing_logs

    return state