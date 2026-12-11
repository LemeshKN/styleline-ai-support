import sqlite3

import pytest
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from langgraph.checkpoint.sqlite import SqliteSaver

from graph.state import TicketState
from agents.escalation_agent import escalation_agent
from agents.send_reply_agent import send_reply_agent


def _stub_intake(state):
    return state


def build_test_graph(checkpointer):
    graph = StateGraph(TicketState)
    graph.add_node("intake", _stub_intake)
    graph.add_node("escalation", escalation_agent)
    graph.add_node("send_reply", send_reply_agent)
    graph.add_edge(START, "intake")
    graph.add_edge("intake", "escalation")
    graph.add_edge("escalation", "send_reply")
    graph.add_edge("send_reply", END)
    return graph.compile(checkpointer=checkpointer)


@pytest.fixture
def test_graph():
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    return build_test_graph(SqliteSaver(conn))


def _refund_ticket_state(ticket_id):
    return {
        "ticket_id": ticket_id,
        "ticket_text": "I want a refund for my order",
        "intent": "Refund & Return",
        "intent_confidence": 0.95,
        "priority": "Medium",
        "sentiment": "NEGATIVE",
        "retrieval_top_score": 0.90,
        "response": "Here is our refund policy...",
        "agent_logs": [],
    }


def test_graph_pauses_on_policy_requiring_review(test_graph):
    config = {"configurable": {"thread_id": "TEST-PAUSE-1"}}
    result = test_graph.invoke(_refund_ticket_state("TEST-PAUSE-1"), config=config)
    assert "__interrupt__" in result
    assert "reply_sent" not in result
    interrupt_payload = result["__interrupt__"][0].value
    assert interrupt_payload["routing_decision"] == "pause_for_human"
    assert interrupt_payload["predicted_category"] == "Refund & Return"


def test_state_persists_across_the_pause(test_graph):
    config = {"configurable": {"thread_id": "TEST-PAUSE-2"}}
    test_graph.invoke(_refund_ticket_state("TEST-PAUSE-2"), config=config)
    snapshot = test_graph.get_state(config)
    assert "escalation" in snapshot.next
    assert snapshot.values["ticket_id"] == "TEST-PAUSE-2"
    assert len(snapshot.tasks[0].interrupts) == 1


def test_resume_with_approval_sends_reply(test_graph):
    config = {"configurable": {"thread_id": "TEST-APPROVE"}}
    test_graph.invoke(_refund_ticket_state("TEST-APPROVE"), config=config)
    final_state = test_graph.invoke(
        Command(resume={"approved": True, "notes": "Looks correct, approving.", "edited_reply": None}),
        config=config,
    )
    assert "__interrupt__" not in final_state
    assert final_state["reply_sent"] is True
    assert final_state["status"] == "sent"
    assert final_state["response"] == "Here is our refund policy..."


def test_resume_with_approval_and_edit_uses_edited_reply(test_graph):
    config = {"configurable": {"thread_id": "TEST-APPROVE-EDIT"}}
    test_graph.invoke(_refund_ticket_state("TEST-APPROVE-EDIT"), config=config)
    final_state = test_graph.invoke(
        Command(resume={"approved": True, "notes": "Tweaked the wording.",
                         "edited_reply": "Here is our updated refund policy..."}),
        config=config,
    )
    assert final_state["reply_sent"] is True
    assert final_state["status"] == "sent"
    assert final_state["sent_reply"] == "Here is our updated refund policy..."


def test_resume_with_rejection_does_not_send(test_graph):
    config = {"configurable": {"thread_id": "TEST-REJECT"}}
    test_graph.invoke(_refund_ticket_state("TEST-REJECT"), config=config)
    final_state = test_graph.invoke(
        Command(resume={"approved": False, "notes": "Refund not eligible, do not send this.",
                         "edited_reply": None}),
        config=config,
    )
    assert "__interrupt__" not in final_state
    assert final_state["reply_sent"] is False
    assert final_state["status"] == "review_rejected"
    assert final_state["response"] == "Here is our refund policy..."
