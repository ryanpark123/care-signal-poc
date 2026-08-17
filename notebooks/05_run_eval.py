# Databricks notebook source
# MAGIC %md
# MAGIC # 05 — Combined Eval: SQL Accuracy + Risk-Flagging Sensitivity/Specificity
# MAGIC Runs both eval sets: 15 multi-table SQL questions, and the risk-flagging agent
# MAGIC against 20 scripted residents (10 with a concerning note pattern, 10 with only
# MAGIC normal notes) — a sensitivity/specificity-style eval.
# MAGIC
# MAGIC Run `00`, `01`, `02` first.

# COMMAND ----------

# MAGIC %pip install --upgrade anthropic typing_extensions

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys
sys.path.append("/Workspace/Users/<your-email>/care-signal-poc/src")   # adjust to your path
sys.path.append("/Workspace/Users/<your-email>/care-signal-poc/eval")  # adjust to your path

from claude_client import get_client
from run_eval import run_sql_eval, run_risk_eval
import json
from datetime import datetime

api_key = dbutils.secrets.get(scope="claude-poc", key="anthropic_api_key")
client = get_client(api_key)

QUESTIONS_PATH = "/Workspace/Users/<your-email>/care-signal-poc/eval/eval_questions.json"           # adjust
GROUND_TRUTH_PATH = "/Workspace/Users/<your-email>/care-signal-poc/eval/risk_eval_residents.json"    # adjust

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 1 — SQL eval

# COMMAND ----------

TABLES = ["observations_clean", "vitals_clean", "registry_clean", "medications_clean"]
sql_eval = run_sql_eval(client, spark, TABLES, QUESTIONS_PATH)
print(json.dumps(sql_eval["summary"], indent=2))
for r in sql_eval["results"]:
    status = "PASS" if r["correct"] else "FAIL"
    print(f"[{status}] {r['id']}: {r['question']}")
    if not r["correct"]:
        print(f"    -> {r['notes']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Part 2 — Risk-flagging eval

# COMMAND ----------

all_registry = {r["resident_id"]: r["resident_name"] for r in spark.table("registry_clean").collect()}
all_notes = [r.asDict() for r in spark.table("observations_clean").collect()]
all_vitals = [r.asDict() for r in spark.table("vitals_clean").collect()]

notes_by_resident = {}
for n in all_notes:
    notes_by_resident.setdefault(n["resident_id"], []).append(n)

vitals_by_resident = {}
for v in all_vitals:
    vitals_by_resident.setdefault(v["resident_id"], []).append(v)

risk_eval = run_risk_eval(client, notes_by_resident, vitals_by_resident, all_registry, GROUND_TRUTH_PATH)
print(json.dumps(risk_eval["summary"], indent=2))
for r in risk_eval["results"]:
    status = "PASS" if r["correct"] else "FAIL"
    print(f"[{status}] {r['resident_id']}: expected_flag={r['expected_flag']}, "
          f"got risk_level={r['risk_level']} ({r['category']})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log both runs

# COMMAND ----------

run_row = spark.createDataFrame([{
    "run_timestamp": datetime.utcnow().isoformat(),
    "sql_accuracy": sql_eval["summary"]["accuracy"],
    "risk_accuracy": risk_eval["summary"]["accuracy"],
    "risk_sensitivity": risk_eval["summary"]["sensitivity_caught_concerning"],
    "risk_specificity": risk_eval["summary"]["specificity_left_normal_alone"],
}])
run_row.write.mode("append").saveAsTable("care_signal_eval_runs")
display(spark.table("care_signal_eval_runs").orderBy("run_timestamp", ascending=False))
