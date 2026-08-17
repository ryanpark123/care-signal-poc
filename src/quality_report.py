"""Consolidation quality report — same pattern as the retail-lake POC, themed for
care facility data."""

import json
from claude_client import ask_claude


def generate_consolidation_report(client, mapping: dict, match_rates: dict) -> str:
    system = (
        "You are a data platform engineer summarizing a multi-source data consolidation job "
        "for a care facility's data team. Start the first line with 'Severity: Low', "
        "'Severity: Medium', or 'Severity: High' based on how much data failed to join "
        "cleanly, then 2-4 key findings citing actual numbers, then 1-3 concrete next steps. "
        "Call out anything flagged for human review during schema mapping. No fluff. "
        "This report is about DATA PIPELINE quality, not patient clinical status."
    )
    user_prompt = (
        f"Schema mapping decisions:\n{json.dumps(mapping, indent=2, default=str)}\n\n"
        f"Join match-rate stats:\n{json.dumps(match_rates, indent=2, default=str)}\n\n"
        "Write the report now."
    )
    return ask_claude(client, system, user_prompt)
