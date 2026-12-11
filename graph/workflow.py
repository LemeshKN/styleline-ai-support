
import sqlite3
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langgraph.checkpoint.sqlite import SqliteSaver

from graph.state import TicketState
from database.db import save_ticket, update_review_audit

from graph.nodes import (
    intake_node,
    classification_node,
    priority_node,
    retrieval_node,
    response_node,
    grounding_node,
    escalation_node,
    send_reply_node,
    logging_node,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "database"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = CHECKPOINT_DIR / "checkpoints.db"

_checkpoint_conn = sqlite3.connect(str(CHECKPOINT_PATH), check_same_thread=False)
checkpointer = SqliteSaver(_checkpoint_conn)


def build_workflow():
    graph = StateGraph(TicketState)

    graph.add_node("intake", intake_node)
    graph.add_node("classification", classification_node)
    graph.add_node("priority", priority_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("response", response_node)
    graph.add_node("grounding", grounding_node)
    graph.add_node("escalation", escalation_node)
    graph.add_node("send_reply", send_reply_node)
    graph.add_node("logging", logging_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "classification")
    graph.add_edge("classification", "priority")
    graph.add_edge("priority", "retrieval")
    graph.add_edge("retrieval", "response")
    graph.add_edge("response", "grounding")
    graph.add_edge("grounding", "escalation")
    graph.add_edge("escalation", "send_reply")
    graph.add_edge("send_reply", "logging")
    graph.add_edge("logging", END)

    return graph.compile(checkpointer=checkpointer)


ticket_workflow = build_workflow()


def _generate_ticket_id() -> str:
    from datetime import datetime
    return "TICKET_" + datetime.now().strftime("%Y%m%d%H%M%S%f")


def _save_pending_review_state(result: dict) -> TicketState:
    interrupt_obj = result["__interrupt__"][0]
    payload = interrupt_obj.value

    pending_state: TicketState = {
        "ticket_id": payload.get("ticket_id") or result.get("ticket_id"),
        "ticket_text": result.get("ticket_text"),
        "intent": payload.get("predicted_category") or result.get("intent"),
        "intent_confidence": result.get("intent_confidence"),
        "sentiment": result.get("sentiment"),
        "sentiment_confidence": result.get("sentiment_confidence"),
        "priority": payload.get("priority") or result.get("priority"),
        "priority_confidence": result.get("priority_confidence"),
        "retrieval_top_score": payload.get("retrieval_score") or result.get("retrieval_top_score"),
        "response": payload.get("suggested_reply") or result.get("response"),
        "escalated": True,
        "escalation_reason": payload.get("reason"),
        "status": "pending_human_review",
        "agent_logs": result.get("agent_logs", []),
    }

    save_ticket(pending_state)
    return pending_state


def process_ticket(ticket_text: str) -> TicketState:
    if not ticket_text or not ticket_text.strip():
        raise ValueError("Ticket text cannot be empty.")

    ticket_id = _generate_ticket_id()

    initial_state: TicketState = {
        "ticket_id": ticket_id,
        "ticket_text": ticket_text.strip(),
    }

    config = {"configurable": {"thread_id": ticket_id}}
    result = ticket_workflow.invoke(initial_state, config=config)

    if "__interrupt__" in result:
        return _save_pending_review_state(result)

    save_ticket(result)
    return result


def resume_ticket(ticket_id: str, resume_payload: dict, reviewed_by: str = None) -> TicketState:
    config = {"configurable": {"thread_id": str(ticket_id)}}

    result = ticket_workflow.invoke(Command(resume=resume_payload), config=config)

    if "__interrupt__" in result:
        return _save_pending_review_state(result)

    if reviewed_by:
        agent_logs = list(result.get("agent_logs", []))
        agent_logs.append({
            "agent": "Human Reviewer",
            "action": f"Review submitted by {reviewed_by}",
            "reviewed_by": reviewed_by,
            "approved": resume_payload.get("approved"),
            "notes": resume_payload.get("notes", ""),
        })
        result["agent_logs"] = agent_logs

    save_ticket(result)

    if reviewed_by:
        update_review_audit(
            ticket_id=ticket_id,
            decision="approved" if resume_payload.get("approved") else "rejected",
            reviewed_by=reviewed_by,
            review_notes=resume_payload.get("notes", ""),
        )

    return result