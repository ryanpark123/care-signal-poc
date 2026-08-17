# Databricks notebook source
# MAGIC %md
# MAGIC # 03 — Multi-Table Natural Language Query
# MAGIC Ask a plain-English aggregate/statistical question across `observations_clean`,
# MAGIC `vitals_clean`, and `registry_clean`. This is population-level querying, not
# MAGIC individual resident lookup — see `04_risk_flagging_agent.py` for the per-resident
# MAGIC pattern-detection agent.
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
from nl_to_sql_multi import get_multi_table_schema_description, generate_sql_with_retry, explain_results

api_key = dbutils.secrets.get(scope="claude-poc", key="anthropic_api_key")
client = get_client(api_key)

TABLES = ["observations_clean", "vitals_clean", "registry_clean", "medications_clean"]
schema_description = get_multi_table_schema_description(spark, TABLES)
print(schema_description)

# COMMAND ----------

# MAGIC %md
# MAGIC Try: *"What is the average sleep hours by care unit?"* or
# MAGIC *"How many observations were logged during the Night shift?"*

# COMMAND ----------

dbutils.widgets.text("question", "What is the average sleep hours by care unit?")
question = dbutils.widgets.get("question")

outcome = generate_sql_with_retry(client, spark, question, schema_description)
print(f"Success: {outcome['success']} (attempts: {len(outcome['attempts'])})")
for a in outcome["attempts"]:
    status = "FAILED" if a["status"] == "error" else "SUCCEEDED"
    print(f"  attempt {a['attempt']} {status}" + (f": {a.get('error','')}" if a["status"] == "error" else ""))
print("\nFinal SQL:\n", outcome["sql"])

# COMMAND ----------

if outcome["success"]:
    result_df = outcome["result"]
    display(result_df)
    preview = [row.asDict() for row in result_df.limit(20).collect()]
    print(explain_results(client, question, outcome["sql"], preview))
else:
    print("Could not produce a working query after all retries — see attempt history above.")
