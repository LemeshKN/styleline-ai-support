from datetime import datetime

from graph.state import TicketState


def send_reply_agent(state: TicketState) -> TicketState:
    existing_logs = list(state.get("agent_logs", []))

    if not state.get("escalated", False):
        final_reply = state.get("response")
        state["sent_reply"] = final_reply
        state["reply_sent"] = True
        state["status"] = "sent"
        existing_logs.append({
            "agent": "Send Reply Agent",
            "action": "Reply auto-sent to customer (mock)",
            "sent_reply": final_reply,
            "timestamp": datetime.now().isoformat(),
        })
        state["agent_logs"] = existing_logs
        return state

    review = state.get("human_review") or {}
    approved = review.get("approved", False)

    if approved:
        final_reply = review.get("edited_reply") or state.get("response")
        state["sent_reply"] = final_reply
        state["reply_sent"] = True
        state["status"] = "sent"

        existing_logs.append({
            "agent": "Send Reply Agent",
            "action": "Reply sent to customer (mock)",
            "sent_reply": final_reply,
            "timestamp": datetime.now().isoformat(),
        })

    else:
        state["sent_reply"] = None
        state["reply_sent"] = False
        state["status"] = "review_rejected"

        existing_logs.append({
            "agent": "Send Reply Agent",
            "action": "Reply not sent, ticket rejected",
            "notes": review.get("notes"),
            "timestamp": datetime.now().isoformat(),
        })

    state["agent_logs"] = existing_logs
    return state
