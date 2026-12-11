from datetime import datetime

from graph.state import TicketState


def send_reply_agent(state: TicketState) -> TicketState:
    human_review = state.get("human_review")

    if human_review is None:
        reply_sent = True
        status = "completed"
        action = "Reply sent automatically under the auto_send policy"
        notes = ""
    else:
        approved = bool(human_review.get("approved"))
        notes = human_review.get("notes", "") or ""
        edited_reply = human_review.get("edited_reply")

        if approved:
            if edited_reply:
                state["response"] = edited_reply
            reply_sent = True
            status = "review_approved"
            action = "Reply sent after human approval"
        else:
            reply_sent = False
            status = "review_rejected"
            action = "Reply withheld -- rejected by reviewer"

    log_entry = {
        "agent": "Send Reply Agent",
        "action": action,
        "reply_sent": reply_sent,
        "status": status,
        "notes": notes,
        "timestamp": datetime.now().isoformat(),
    }

    existing_logs = list(state.get("agent_logs", []))
    existing_logs.append(log_entry)

    state["reply_sent"] = reply_sent
    state["status"] = status
    state["agent_logs"] = existing_logs

    return state