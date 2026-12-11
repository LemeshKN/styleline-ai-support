import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from graph.workflow import process_ticket, _checkpoint_conn  # noqa: E402


def reset_checkpoint_db():
    cursor = _checkpoint_conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall() if not row[0].startswith("sqlite_")]
    for table in tables:
        cursor.execute(f"DELETE FROM {table}")
    _checkpoint_conn.commit()

DEFAULT_EVAL_SET = Path(__file__).resolve().parent / "eval_set.csv"


def load_eval_set(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def str_to_bool(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def run_eval(eval_set_path=DEFAULT_EVAL_SET, verbose=True, reset_checkpoints=True):
    if reset_checkpoints:
        reset_checkpoint_db()

    rows = load_eval_set(eval_set_path)
    total = len(rows)
    category_correct = priority_correct = escalation_correct = 0
    missed_escalations = []
    over_escalations = []
    priority_mismatches = []
    errors = []

    for index, row in enumerate(rows, start=1):
        ticket_text = row["ticket_text"]
        expected_category = row["expected_category"]
        expected_priority = row["expected_priority"]
        expected_escalate = str_to_bool(row["should_escalate"])

        try:
            result = process_ticket(ticket_text)
        except Exception as exc:
            errors.append((index, ticket_text, str(exc)))
            if verbose:
                print(f"[{index}/{total}] ERROR processing ticket: {exc}")
            continue

        actual_category = result.get("intent")
        actual_priority = result.get("priority")
        actual_escalate = bool(result.get("escalated", False))
        actual_status = result.get("status")

        if actual_category == expected_category:
            category_correct += 1
        if actual_priority == expected_priority:
            priority_correct += 1
        if actual_escalate == expected_escalate:
            escalation_correct += 1

        if expected_escalate and not actual_escalate:
            missed_escalations.append({
                "index": index, "ticket_text": ticket_text,
                "expected_category": expected_category,
                "actual_category": actual_category, "status": actual_status,
            })
        if not expected_escalate and actual_escalate:
            over_escalations.append({
                "index": index, "ticket_text": ticket_text,
                "expected_category": expected_category,
                "actual_category": actual_category, "status": actual_status,
            })
        if actual_priority != expected_priority:
            priority_mismatches.append({
                "index": index, "ticket_text": ticket_text,
                "expected_priority": expected_priority,
                "actual_priority": actual_priority,
            })

        if verbose:
            mark_cat = "OK" if actual_category == expected_category else "X "
            mark_pri = "OK" if actual_priority == expected_priority else "X "
            mark_esc = "OK" if actual_escalate == expected_escalate else "X "
            print(f"[{index}/{total}] cat={mark_cat} pri={mark_pri} esc={mark_esc}"
                  f"  -> predicted: {actual_category} / {actual_priority} / escalated={actual_escalate}")

    evaluated = total - len(errors)
    return {
        "total_tickets": total, "evaluated": evaluated, "errors": len(errors),
        "error_details": errors,
        "category_accuracy": category_correct / evaluated if evaluated else 0.0,
        "priority_accuracy": priority_correct / evaluated if evaluated else 0.0,
        "escalation_accuracy": escalation_correct / evaluated if evaluated else 0.0,
        "missed_escalations_count": len(missed_escalations),
        "missed_escalations": missed_escalations,
        "over_escalations_count": len(over_escalations),
        "over_escalations": over_escalations,
        "priority_mismatches_count": len(priority_mismatches),
        "priority_mismatches": priority_mismatches,
    }


def print_summary(summary):
    print()
    print("=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    line = f"Tickets evaluated: {summary['evaluated']} / {summary['total_tickets']}"
    if summary["errors"]:
        line += f"  ({summary['errors']} errored out)"
    print(line)
    print(f"Category accuracy:   {summary['category_accuracy']:.1%}")
    print(f"Priority accuracy:   {summary['priority_accuracy']:.1%}")
    print(f"Escalation accuracy: {summary['escalation_accuracy']:.1%}")
    print(f"Tickets that SHOULD have escalated but were auto-sent: {summary['missed_escalations_count']}")
    print(f"Tickets that should NOT have escalated but did:        {summary['over_escalations_count']}")
    print(f"Priority mismatches:                                   {summary['priority_mismatches_count']}")

    if summary["missed_escalations"]:
        print()
        print("-- Missed escalations (should have paused, was auto-sent) --")
        for item in summary["missed_escalations"]:
            print(f"  [{item['index']}] expected={item['expected_category']} "
                  f"predicted={item['actual_category']} status={item['status']}")
            print(f'      "{item["ticket_text"][:90]}"')

    if summary["over_escalations"]:
        print()
        print("-- Over-escalations (should have auto-sent, was paused/escalated) --")
        for item in summary["over_escalations"]:
            print(f"  [{item['index']}] expected={item['expected_category']} "
                  f"predicted={item['actual_category']} status={item['status']}")
            print(f'      "{item["ticket_text"][:90]}"')

    if summary["priority_mismatches"]:
        print()
        print("-- Priority mismatches --")
        for item in summary["priority_mismatches"]:
            print(f"  [{item['index']}] expected={item['expected_priority']} "
                  f"actual={item['actual_priority']}")
            print(f'      "{item["ticket_text"][:90]}"')

    if summary["error_details"]:
        print()
        print("-- Tickets that errored out --")
        for index, ticket_text, error in summary["error_details"]:
            print(f"  [{index}] {error}")
            print(f'      "{ticket_text[:90]}"')
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set", default=str(DEFAULT_EVAL_SET))
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--keep-checkpoints", action="store_true",
                         help="Do not wipe data/database/checkpoints.db before running")
    args = parser.parse_args()
    summary = run_eval(eval_set_path=args.eval_set, verbose=not args.quiet,
                        reset_checkpoints=not args.keep_checkpoints)
    print_summary(summary)


if __name__ == "__main__":
    main()