"""
AI-assisted schema mapping for the 3 care-facility sources.

Same pattern as the retail-lake POC: Claude sees each source's raw schema + sample
rows and proposes a mapping to a canonical schema, plus identifies cross-source join
keys even when named differently (here: `caregiver_observations.patient_id` vs
`resident_registry.resident_id`).
"""

from claude_client import ask_claude_json

CANONICAL_SCHEMA_DESCRIPTION = """
Canonical unified schema (a "resident_360" style table):
- resident_id (string)        -- join key
- resident_name (string)
- age (int)
- care_unit (string)
- room_number (string)
- admission_date (date)
- obs_id (string)
- obs_date (date)
- shift (string, normalized casing e.g. "Morning" not "MORNING"/"morning")
- caregiver_id (string)
- note_text (string)
- vitals_recorded_at (date)
- heart_rate (int)
- blood_pressure_systolic (int)
- blood_pressure_diastolic (int)
- weight_lbs (double)
- sleep_hours (double)
- fall_risk_score (int, nullable — only exists after a certain date)
- medication_name (string)
- dosage_mg (int)
- med_administered_at (date)

Note: not every source will map cleanly to this per-resident schema. Some sources (e.g. a
facility-wide shift handoff log) describe the unit/facility as a whole, not one resident —
for those, propose field_mapping as best you can but flag clearly in flagged_for_review that
it doesn't have a per-resident join key, rather than forcing a bad mapping.
"""

SYSTEM_PROMPT = f"""You are a data engineer reconciling schemas from multiple messy sources into
one canonical table for a senior care facility. {CANONICAL_SCHEMA_DESCRIPTION}

Given the raw schema and sample rows for each source, return ONLY a JSON object (no markdown
fences, no commentary) with this exact shape:
{{
  "sources": {{
    "<source_name>": {{
      "field_mapping": {{"<raw_field>": "<canonical_field_or_null>", ...}},
      "notes": ["<any cleaning/normalization needed>", ...]
    }}
  }},
  "join_keys": [
    {{"left_source": "<source>", "left_field": "<field>", "right_source": "<source>",
      "right_field": "<field>", "confidence": "high|medium|low", "reasoning": "<short reason>"}}
  ],
  "flagged_for_review": ["<anything ambiguous a human should double check>", ...]
}}
Only include join_keys you're confident represent the same real-world entity across sources,
even if field names differ."""


def build_schema_summary(source_name: str, columns_and_types: list[tuple], sample_rows: list[dict]) -> dict:
    return {
        "source": source_name,
        "columns": [{"name": c, "type": t} for c, t in columns_and_types],
        "sample_rows": sample_rows[:5],
    }


def propose_schema_mapping(client, source_summaries: list[dict]) -> dict:
    import json
    user_prompt = "Sources:\n\n" + "\n\n".join(json.dumps(s, indent=2, default=str) for s in source_summaries)
    return ask_claude_json(client, SYSTEM_PROMPT, user_prompt)
