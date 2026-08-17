# Databricks notebook source
# MAGIC %md
# MAGIC # 01 — AI-Assisted Schema Mapping
# MAGIC Reads ALL 5 raw sources — now spanning CSV, JSON, Parquet, Excel, and plain text —
# MAGIC through the generic ingestion layer (`src/ingestion.py`), shows Claude each schema +
# MAGIC sample rows, and asks it to propose a canonical field mapping plus cross-source join
# MAGIC keys. This is a genuine test of the "any file type" ingestion claim: 3 different join-key
# MAGIC names for the same real-world entity (`patient_id`, `resident_id`, `resident`) across 3
# MAGIC different file formats, plus one source (the shift handoff log) that intentionally does
# MAGIC NOT cleanly map to the per-resident schema — a good test of whether the mapping step
# MAGIC correctly flags that rather than forcing a bad fit.
# MAGIC
# MAGIC Run `00_generate_sample_sources.py` first.

# COMMAND ----------

# MAGIC %pip install --upgrade anthropic typing_extensions openpyxl

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.append("/Workspace/Users/<your-email>/care-signal-poc/src")  # adjust to your path

from claude_client import get_client
from ingestion import describe_for_mapping
from schema_mapper import propose_schema_mapping
import json

LAKE_PATH = "/Volumes/workspace/default/care_signal_poc"  # adjust to your catalog/Volume

api_key = dbutils.secrets.get(scope="claude-poc", key="anthropic_api_key")
client = get_client(api_key)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load all 5 sources through the SAME generic loader — no per-format special-casing
# MAGIC needed here, `describe_for_mapping` auto-detects format from the file extension.

# COMMAND ----------

source_files = {
    "caregiver_observations": f"{LAKE_PATH}/caregiver_observations.csv",
    "patient_vitals": f"{LAKE_PATH}/patient_vitals.json",
    "resident_registry": f"{LAKE_PATH}/resident_registry.parquet",
    "medication_administration": f"{LAKE_PATH}/medication_administration.xlsx",
    "shift_handoff_log": f"{LAKE_PATH}/shift_handoff_log.txt",
}

source_summaries = []
for name, path in source_files.items():
    summary = describe_for_mapping(spark, name, path)
    print(f"{name}: detected as {summary['detected_format']}, {len(summary['columns'])} columns")
    source_summaries.append(summary)

# COMMAND ----------

mapping = propose_schema_mapping(client, source_summaries)
print(json.dumps(mapping, indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity checks

# COMMAND ----------

join_key_pairs = [{jk["left_field"], jk["right_field"]} for jk in mapping.get("join_keys", [])]
checks = [
    ({"patient_id", "resident_id"}, "patient_id <-> resident_id"),
    ({"patient_id", "resident"}, "patient_id <-> resident"),
    ({"resident_id", "resident"}, "resident_id <-> resident"),
]
for pair, label in checks:
    found = pair in join_key_pairs
    print(f"Identified {label}: {found}")

print("\nFlagged for human review (expect the handoff log to show up here — it has no clean per-resident key):")
for item in mapping.get("flagged_for_review", []):
    print(f"  - {item}")

# COMMAND ----------

mapping_df = spark.createDataFrame([{"mapping_json": json.dumps(mapping)}])
mapping_df.write.mode("overwrite").saveAsTable("schema_mapping_output")
print("Mapping saved to schema_mapping_output table.")
