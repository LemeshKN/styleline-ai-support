import json
import re
from datetime import datetime

from graph.state import TicketState
from llm.gemini_client import generate_response

MAX_ATTEMPTS = 2


def grounding_agent(state: TicketState) -> TicketState:
    response = state.get("response", "")
    retrieved_documents = state.get("retrieved_documents", [])

    if not response or not retrieved_documents:
        return _record(state, supported=True, unsupported_claims=[],
                        method="skipped_no_context", error=None)

    faq_context = "\n\n".join(
        (f"FAQ {index}:\nQuestion: {document.get('question', '')}\n"
         f"Answer: {document.get('answer', '')}")
        for index, document in enumerate(retrieved_documents[:5], start=1)
    )

    prompt = f"""
You are a strict fact-checker reviewing a customer support reply
before it is sent.

DRAFT REPLY:
{response}

SOURCE FAQ TEXT (the only allowed source of factual claims):
{faq_context}

TASK:
Decide whether every factual claim in the draft reply is directly
supported by the source FAQ text above. A claim is NOT supported if
it states a policy, timeline, refund eligibility, account action, or
outcome that the FAQ text does not actually say.

Respond with ONLY a JSON object, no other text, in exactly this
shape:
{{"supported": true, "unsupported_claims": []}}

List each unsupported claim as a short quote or paraphrase. If
everything is supported, return an empty list.
"""

    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw = generate_response(prompt)
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            continue

        parsed = _parse_grounding_json(raw)

        if parsed is None:
            last_error = f"Attempt {attempt}: could not parse grounding response as JSON"
            continue

        supported = bool(parsed.get("supported", True))
        unsupported_claims = list(parsed.get("unsupported_claims") or [])

        return _record(state, supported=supported, unsupported_claims=unsupported_claims,
                        method="gemini", error=None)

    return _record(state, supported=False, unsupported_claims=[],
                    method="fallback_check_failed", error=last_error)


def _parse_grounding_json(raw: str):
    if not raw:
        return None

    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(parsed, dict) or "supported" not in parsed:
        return None

    return parsed


def _record(state, supported, unsupported_claims, method, error):
    log_entry = {
        "agent": "Grounding Agent",
        "action": ("Verified response is grounded in FAQ text" if supported
                   else "Response is NOT fully grounded in FAQ text"),
        "grounding_supported": supported,
        "unsupported_claims": unsupported_claims,
        "check_method": method,
        "timestamp": datetime.now().isoformat(),
    }
    if error:
        log_entry["check_error"] = error

    existing_logs = list(state.get("agent_logs", []))
    existing_logs.append(log_entry)

    state["grounding_supported"] = supported
    state["grounding_unsupported_claims"] = unsupported_claims
    state["agent_logs"] = existing_logs
    state["status"] = "grounding_completed"

    return state