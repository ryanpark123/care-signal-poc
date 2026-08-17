"""
Combined eval harness:
  1. Multi-table SQL join accuracy (same positional-comparison pattern as prior POCs —
     compare by column position, not exact name, since the agent can alias however it wants).
  2. Risk-flagging agent accuracy against the scripted "concerning" / "normal-only" residents
     in risk_eval_residents.json — a sensitivity/specificity-style eval.
"""

import json

from claude_client import get_client
from nl_to_sql_multi import get_multi_table_schema_description, generate_sql_with_retry
from risk_flagging import assess_resident


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


# ---- SQL eval (same pattern as prior POCs) ----

def _values_positional(rows: list[dict], n: int):
    return sorted(
        tuple(round(v, 2) if isinstance(v, float) else v for v in list(r.values())[:n])
        for r in rows
    )


def score_sql_question(client, spark, q: dict, schema_description: str) -> dict:
    outcome = generate_sql_with_retry(client, spark, q["question"], schema_description)
    result = {"id": q["id"], "question": q["question"], "agent_sql": outcome["sql"],
              "attempts": len(outcome["attempts"]), "agent_executed": outcome["success"],
              "correct": False, "notes": ""}
    if not outcome["success"]:
        result["notes"] = "Agent SQL never executed successfully."
        return result

    try:
        reference_rows = [r.asDict() for r in spark.sql(q["reference_sql"]).collect()]
        agent_rows = [r.asDict() for r in outcome["result"].collect()]
    except Exception as e:  # noqa: BLE001
        result["notes"] = f"Error collecting rows for comparison: {e}"
        return result

    n_cols = len(q["compare_columns"])
    tolerance = q.get("numeric_tolerance", 0)
    try:
        ref_values = _values_positional(reference_rows, n_cols)
        agent_values = _values_positional(agent_rows, n_cols)
        if tolerance and all(isinstance(v, (int, float)) for row in ref_values for v in row):
            correct = len(ref_values) == len(agent_values) and all(
                abs(r_v - a_v) <= tolerance
                for r_row, a_row in zip(ref_values, agent_values)
                for r_v, a_v in zip(r_row, a_row)
            )
        else:
            correct = ref_values == agent_values
        result["correct"] = correct
        if not correct:
            result["notes"] = f"expected={ref_values[:5]} got={agent_values[:5]}"
    except Exception as e:  # noqa: BLE001
        result["notes"] = f"Error comparing results: {e}"
    return result


def run_sql_eval(client, spark, table_names: list[str], questions_path: str) -> dict:
    schema_description = get_multi_table_schema_description(spark, table_names)
    questions = load_json(questions_path)
    results = [score_sql_question(client, spark, q, schema_description) for q in questions]

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    avg_attempts = sum(r["attempts"] for r in results) / total if total else 0
    return {
        "summary": {
            "total_questions": total, "correct": correct,
            "accuracy": round(correct / total, 3) if total else 0,
            "avg_attempts_per_question": round(avg_attempts, 2),
        },
        "results": results,
    }


# ---- Risk-flagging eval ----

def run_risk_eval(client, notes_by_resident: dict, vitals_by_resident: dict,
                   resident_names: dict, ground_truth_path: str) -> dict:
    """notes_by_resident / vitals_by_resident: {resident_id: [list of dicts]}
    resident_names: {resident_id: name}"""
    ground_truth = load_json(ground_truth_path)
    should_flag = set(ground_truth["should_flag"])
    should_not_flag = set(ground_truth["should_not_flag"])
    all_ids = list(should_flag) + list(should_not_flag)

    results = []
    for rid in all_ids:
        assessment = assess_resident(
            client, rid, resident_names.get(rid, rid),
            notes_by_resident.get(rid, []), vitals_by_resident.get(rid, []),
        )
        flagged = assessment["risk_level"] in ("Medium", "High")
        expected_flag = rid in should_flag
        results.append({
            "resident_id": rid, "expected_flag": expected_flag, "actual_flag": flagged,
            "risk_level": assessment["risk_level"], "category": assessment.get("category"),
            "correct": flagged == expected_flag,
        })

    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    true_positives = sum(1 for r in results if r["expected_flag"] and r["actual_flag"])
    false_negatives = sum(1 for r in results if r["expected_flag"] and not r["actual_flag"])
    true_negatives = sum(1 for r in results if not r["expected_flag"] and not r["actual_flag"])
    false_positives = sum(1 for r in results if not r["expected_flag"] and r["actual_flag"])

    sensitivity = round(true_positives / (true_positives + false_negatives), 3) if (true_positives + false_negatives) else None
    specificity = round(true_negatives / (true_negatives + false_positives), 3) if (true_negatives + false_positives) else None

    return {
        "summary": {
            "total_residents": total, "correct": correct,
            "accuracy": round(correct / total, 3) if total else 0,
            "sensitivity_caught_concerning": sensitivity,
            "specificity_left_normal_alone": specificity,
            "true_positives": true_positives, "false_negatives": false_negatives,
            "true_negatives": true_negatives, "false_positives": false_positives,
        },
        "results": results,
    }
