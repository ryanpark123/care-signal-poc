# Databricks notebook source
# MAGIC %md
# MAGIC # 02 — Consolidation Pipeline
# MAGIC Cleans all sources (now via the generic `ingestion.load_any` for the newer Excel
# MAGIC source too), builds `resident_360` (observations + registry), `vitals_clean`, and
# MAGIC `medications_clean`, and generates a consolidation quality report.
# MAGIC
# MAGIC Run `00` and `01` first.

# COMMAND ----------

# MAGIC %pip install --upgrade anthropic typing_extensions openpyxl

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.append("/Workspace/Users/<your-email>/care-signal-poc/src")  # adjust to your path

from claude_client import get_client
from ingestion import load_any
from consolidation import clean_observations, clean_vitals, clean_registry, clean_medications, build_unified_table, compute_match_rates
from quality_report import generate_consolidation_report
import json

LAKE_PATH = "/Volumes/workspace/default/care_signal_poc"  # adjust to your catalog/Volume

api_key = dbutils.secrets.get(scope="claude-poc", key="anthropic_api_key")
client = get_client(api_key)

# COMMAND ----------

obs_raw = load_any(spark, f"{LAKE_PATH}/caregiver_observations.csv")
vitals_raw = load_any(spark, f"{LAKE_PATH}/patient_vitals.json")
registry_raw = load_any(spark, f"{LAKE_PATH}/resident_registry.parquet")
medications_raw = load_any(spark, f"{LAKE_PATH}/medication_administration.xlsx")

mapping_row = spark.table("schema_mapping_output").collect()[0]
mapping = json.loads(mapping_row["mapping_json"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register + persist cleaned tables

# COMMAND ----------

clean_observations(obs_raw).write.mode("overwrite").saveAsTable("observations_clean")
clean_vitals(vitals_raw).write.mode("overwrite").saveAsTable("vitals_clean")
clean_registry(registry_raw).write.mode("overwrite").saveAsTable("registry_clean")
clean_medications(medications_raw).write.mode("overwrite").saveAsTable("medications_clean")
print("Cleaned tables registered: observations_clean, vitals_clean, registry_clean, medications_clean")

# COMMAND ----------

unified = build_unified_table(obs_raw, vitals_raw, registry_raw)
unified.write.mode("overwrite").saveAsTable("resident_360")
print(f"resident_360 built: {unified.count():,} rows")
display(unified.limit(10))

# COMMAND ----------

match_rates = compute_match_rates(unified)
print(json.dumps(match_rates, indent=2))

report = generate_consolidation_report(client, mapping, match_rates)
print(report)
