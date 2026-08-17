# Databricks notebook source
# MAGIC %md
# MAGIC # 04 — Early-Warning / Risk-Flagging Agent
# MAGIC
# MAGIC **This is a pattern-detection triage aid for care staff — NOT a diagnostic tool.**
# MAGIC It reads a resident's recent caregiver notes + vitals trend and flags patterns
# MAGIC that may warrant a closer look by qualified clinical staff. It never states a
# MAGIC diagnosis. All data in this POC is synthetic.
# MAGIC
# MAGIC Run `00`, `01`, `02` first.

# COMMAND ----------

# MAGIC %pip install --upgrade anthropic typing_extensions

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.append("/Workspace/Users/<your-email>/care-signal-poc/src")  # adjust to your path

from claude_client import get_client
from risk_flagging import assess_resident
import json

api_key = dbutils.secrets.get(scope="claude-poc", key="anthropic_api_key")
client = get_client(api_key)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Assess a single resident

# COMMAND ----------

dbutils.widgets.text("resident_id", "RES-0001")
resident_id = dbutils.widgets.get("resident_id")

registry_row = spark.table("registry_clean").filter(f"resident_id = '{resident_id}'").collect()
resident_name = registry_row[0]["resident_name"] if registry_row else resident_id

notes = [r.asDict() for r in spark.table("observations_clean").filter(f"resident_id = '{resident_id}'").collect()]
vitals = [r.asDict() for r in spark.table("vitals_clean").filter(f"resident_id = '{resident_id}'").collect()]

assessment = assess_resident(client, resident_id, resident_name, notes, vitals)
print(json.dumps(assessment, indent=2, default=str))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scan multiple residents at once
# MAGIC In a real deployment this would run on a schedule (e.g. nightly) rather than
# MAGIC on-demand per resident — this cell simulates that batch pattern over a small set.

# COMMAND ----------

sample_resident_ids = [r["resident_id"] for r in spark.table("registry_clean").limit(15).collect()]

scan_results = []
for rid in sample_resident_ids:
    reg = spark.table("registry_clean").filter(f"resident_id = '{rid}'").collect()
    name = reg[0]["resident_name"] if reg else rid
    n = [r.asDict() for r in spark.table("observations_clean").filter(f"resident_id = '{rid}'").collect()]
    v = [r.asDict() for r in spark.table("vitals_clean").filter(f"resident_id = '{rid}'").collect()]
    scan_results.append(assess_resident(client, rid, name, n, v))

flagged = [r for r in scan_results if r["risk_level"] in ("Medium", "High")]
print(f"Scanned {len(scan_results)} residents — {len(flagged)} flagged for review:\n")
for r in flagged:
    print(f"[{r['risk_level']}] {r['resident_name']} ({r['resident_id']}) — {r['category']}")
    print(f"  Next step: {r['recommended_next_step']}\n")
