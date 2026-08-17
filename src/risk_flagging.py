"""
Early-warning agent — reads a resident's recent caregiver notes + vitals trend and
flags patterns worth a staff/clinical second look.

CRITICAL FRAMING, enforced in the system prompt below: this is a PATTERN-DETECTION
TRIAGE AID for care staff, not a diagnostic tool. It never claims a diagnosis, never
names a specific condition as confirmed, and every output explicitly routes to
"recommend review by qualified clinical staff" rather than a conclusion. This mirrors
how real clinical-adjacent software is scoped — flag-for-human-review, not decide.

This module works over plain Python dicts/lists (not Spark DataFrames directly) so
the same code runs identically in the Databricks notebooks and the local Streamlit
demo — the notebook layer converts Spark rows to dicts before calling in.
"""

import json
from claude_client import ask_claude_json
from reference_knowledge import REFERENCE_CATEGORIES

RISK_SYSTEM_PROMPT = f"""You are a pattern-detection assistant for senior care facility staff.
Your ONLY job is to help staff notice patterns across many caregiver notes that a person
reading one note at a time might miss — you are NOT a diagnostic tool and must never behave
like one.

{REFERENCE_CATEGORIES}

STRICT RULES — every response must follow these:
- NEVER state or imply a specific diagnosis (e.g. never say "this resident has dementia").
- NEVER present your output as a medical conclusion. Frame everything as "a pattern that may
  warrant review by qualified clinical staff," not a finding.
- Base your assessment ONLY on the notes and vitals actually provided — do not invent details.
- A single unusual note is usually not significant on its own; look for a recurring pattern
  across multiple notes, or a real change from what the notes describe as that person's norm.
- If there's no meaningful pattern, say so plainly (risk_level "None" or "Low") rather than
  manufacturing concern.

Return ONLY a JSON object (no markdown fences, no commentary) with this exact shape:
{{
  "risk_level": "None" | "Low" | "Medium" | "High",
  "category": "<one of: memory/repetition, disorientation, language, misplacing items, mood/behavior change, task difficulty, physical/vitals, none>",
  "supporting_observations": ["<short paraphrase of 1-3 specific notes that informed this>", ...],
  "recommended_next_step": "<a specific, appropriately cautious next step for staff, e.g. 'flag for review by the care coordinator at next rounds' — never a treatment or diagnosis>",
  "reasoning": "<1-2 sentences on why this level, referencing the actual pattern or lack thereof>"
}}"""


def summarize_vitals_trend(vitals: list[dict]) -> dict:
    """Compute a simple trend summary from a resident's vitals readings (plain dicts,
    each with at least vitals_recorded_at, sleep_hours, and optionally fall_risk_score).
    Not clinical logic — just enough of a signal to give the agent trend context."""
    if not vitals:
        return {"reading_count": 0}

    sorted_v = sorted(vitals, key=lambda v: v.get("vitals_recorded_at", ""))
    sleep_values = [v["sleep_hours"] for v in sorted_v if v.get("sleep_hours") is not None]
    fall_scores = [(v.get("vitals_recorded_at"), v["fall_risk_score"]) for v in sorted_v if v.get("fall_risk_score") is not None]

    summary = {"reading_count": len(sorted_v)}
    if sleep_values:
        recent = sleep_values[-3:]
        earlier = sleep_values[:-3] if len(sleep_values) > 3 else sleep_values
        summary["recent_avg_sleep_hours"] = round(sum(recent) / len(recent), 1)
        summary["earlier_avg_sleep_hours"] = round(sum(earlier) / len(earlier), 1) if earlier else None
    if fall_scores:
        summary["latest_fall_risk_score"] = fall_scores[-1][1]
        summary["latest_fall_risk_date"] = fall_scores[-1][0]

    return summary


def assess_resident(client, resident_id: str, resident_name: str, notes: list[dict], vitals: list[dict]) -> dict:
    """notes: list of {"obs_date":..., "shift":..., "note_text":...}
    vitals: list of {"vitals_recorded_at":..., "sleep_hours":..., "fall_risk_score":..., ...}"""
    vitals_summary = summarize_vitals_trend(vitals)
    notes_sorted = sorted(notes, key=lambda n: n.get("obs_date", ""), reverse=True)[:15]

    user_prompt = (
        f"Resident: {resident_name} (ID: {resident_id})\n\n"
        f"Recent caregiver notes (most recent first):\n"
        + "\n".join(f"- [{n.get('obs_date','?')}, {n.get('shift','?')} shift] {n.get('note_text','')}" for n in notes_sorted)
        + f"\n\nVitals trend summary:\n{json.dumps(vitals_summary, indent=2, default=str)}\n\n"
        "Assess this resident now, following the rules above."
    )

    result = ask_claude_json(client, RISK_SYSTEM_PROMPT, user_prompt)
    result["resident_id"] = resident_id
    result["resident_name"] = resident_name
    result["notes_considered"] = len(notes_sorted)
    return result
