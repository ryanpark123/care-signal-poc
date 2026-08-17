# Databricks notebook source
# MAGIC %md
# MAGIC # Generate Sample Care Facility Data (SYNTHETIC ONLY)
# MAGIC
# MAGIC **All data in this notebook is entirely synthetic/fabricated — no real residents,
# MAGIC no real facility, no real caregiver notes. Names, IDs, and observations are
# MAGIC randomly generated or drawn from generic templates for demo purposes only.**
# MAGIC
# MAGIC Creates 3 messy sources landing in the "lake," same real-world-messiness pattern
# MAGIC as a prior POC, now healthcare-themed:
# MAGIC - `caregiver_observations.csv` — free-text shift notes, mixed shift-label casing,
# MAGIC   mixed date formats
# MAGIC - `patient_vitals.json` — periodic vitals, with a genuine mid-stream schema change
# MAGIC   (a `fall_risk_score` field only exists from a certain date on — simulates a new
# MAGIC   assessment tool being rolled out partway through)
# MAGIC - `resident_registry.parquet` — demographic/facility data, uses `resident_id` while
# MAGIC   the observations source calls the same person `patient_id` (the classic
# MAGIC   mismatched-join-key problem)
# MAGIC
# MAGIC A subset of residents are intentionally scripted with realistic "concerning" or
# MAGIC clearly "normal" note patterns — this labeled subset is what `eval/risk_eval_residents.json`
# MAGIC scores the early-warning agent against. This is a labeling convenience for testing
# MAGIC the agent, not a claim about real risk factors.

# COMMAND ----------

import random
from datetime import date, timedelta

random.seed(11)

LAKE_PATH = "/Volumes/workspace/default/care_signal_poc"  # adjust to your Volume/catalog

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Resident registry (Parquet) — uses `resident_id`

# COMMAND ----------

first_names = ["Eleanor", "Robert", "Margaret", "Walter", "Dorothy", "Harold", "Ruth", "Frank",
               "Helen", "Arthur", "Betty", "George", "Alice", "Edward", "Mildred", "Raymond",
               "Frances", "Donald", "Virginia", "Kenneth"]
last_names = ["Anderson", "Brooks", "Coleman", "Diaz", "Ellis", "Foster", "Grant", "Hayes",
              "Ingram", "Jenkins", "Kelly", "Lawson", "Mercer", "Nolan", "Ortiz", "Perry"]
care_units = ["Memory Care", "Assisted Living", "Skilled Nursing"]

residents = []
for i in range(1, 61):
    admission = date(2024, 1, 1) + timedelta(days=random.randint(0, 600))
    residents.append({
        "resident_id": f"RES-{i:04d}",
        "resident_name": f"{random.choice(first_names)} {random.choice(last_names)}",
        "age": random.randint(68, 96),
        "care_unit": random.choice(care_units),
        "room_number": f"{random.randint(1,4)}{random.randint(0,9)}{random.randint(0,9)}",
        "admission_date": admission.isoformat(),
    })

registry_df = spark.createDataFrame(residents)
registry_df.write.mode("overwrite").parquet(f"{LAKE_PATH}/resident_registry.parquet")
print(f"Wrote {len(residents)} residents to resident_registry.parquet")
display(registry_df.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Patient vitals (JSON) — mid-stream schema change (`fall_risk_score` added later)

# COMMAND ----------

resident_ids = [r["resident_id"] for r in residents]
FALL_RISK_TOOL_ROLLOUT = date(2026, 4, 1)  # assessment tool introduced partway through

vitals_rows = []
for r in residents:
    n_readings = random.randint(6, 10)
    base_sleep = random.uniform(6.0, 8.0)
    for j in range(n_readings):
        recorded = date(2026, 1, 1) + timedelta(days=random.randint(0, 210))
        row = {
            "resident_id": r["resident_id"],
            "recorded_at": recorded.isoformat(),
            "heart_rate": random.randint(58, 92),
            "blood_pressure_systolic": random.randint(105, 145),
            "blood_pressure_diastolic": random.randint(65, 90),
            "weight_lbs": round(random.uniform(110, 210), 1),
            "sleep_hours": round(max(2.0, base_sleep + random.uniform(-1.5, 1.5)), 1),
        }
        if recorded >= FALL_RISK_TOOL_ROLLOUT:
            row["fall_risk_score"] = random.randint(1, 10)  # 1=low, 10=high
        vitals_rows.append(row)

vitals_df = spark.createDataFrame(vitals_rows)
vitals_df.write.mode("overwrite").json(f"{LAKE_PATH}/patient_vitals.json")
n_with_score = sum(1 for r in vitals_rows if "fall_risk_score" in r)
print(f"Wrote {len(vitals_rows)} vitals readings ({n_with_score} have the newer `fall_risk_score` field)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Caregiver observations (CSV) — free-text notes, mixed casing/date formats
# MAGIC ### Includes scripted "concerning" and "normal" residents for eval purposes

# COMMAND ----------

shift_labels_mixed = ["Morning", "morning", "MORNING", "Afternoon", "afternoon", "Evening", "Night", "night"]
date_formats = ["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"]

NORMAL_NOTES = [
    "Had a good appetite at breakfast and lunch today.",
    "Enjoyed the music therapy session this afternoon.",
    "Visited with family, in good spirits.",
    "No concerns to report this shift.",
    "Completed morning walk without assistance.",
    "Slept well through the night per overnight check.",
    "Participated actively in the bingo game this afternoon.",
    "Ate all of dinner and asked for seconds on dessert.",
    "Chatted happily with roommate during lunch.",
    "Took usual afternoon walk in the garden, seemed content.",
]

# Paraphrased categories of change (see src/reference_knowledge.py) turned into
# realistic-sounding caregiver note templates for the scripted "concerning" residents.
CONCERNING_NOTES = [
    "Asked what time lunch was three separate times within the same hour.",
    "Could not recall my name today despite being told twice this shift.",
    "Seemed unsure what day of the week it was during morning check-in.",
    "Was found in the east hallway saying she was looking for her old house.",
    "Tried to leave through the courtyard door, said he needed to catch a bus.",
    "Paused frequently searching for words during conversation, more than usual.",
    "Reported his glasses were stolen; found them in the freezer later.",
    "Could not find her room and asked staff to help twice this shift.",
    "Seemed unusually withdrawn and skipped the afternoon activity she normally enjoys.",
    "Was irritable with staff today, uncharacteristic of her usual demeanor.",
    "Needed step-by-step reminders to get dressed today, previously independent with this.",
    "Had trouble following the bingo card numbers during today's game, unlike usual.",
]

# 10 residents scripted with a realistic pattern of concerning notes (mixed with some
# normal ones, since real logs aren't concerning every single entry). Picked by fixed
# ID slice (not random.sample) so this stays identical across the Spark and local/pandas
# implementations regardless of any difference in random call ordering elsewhere.
concerning_resident_ids = resident_ids[0:10]   # RES-0001 .. RES-0010
# 10 different residents scripted with ONLY normal notes.
normal_only_resident_ids = resident_ids[10:20]  # RES-0011 .. RES-0020

obs_rows = []
obs_counter = 1
start = date(2026, 1, 1)

for r in residents:
    rid = r["resident_id"]
    if rid in concerning_resident_ids:
        n_notes = random.randint(8, 12)
        note_pool_weighted = CONCERNING_NOTES * 3 + NORMAL_NOTES  # concerning notes dominate but not exclusively
    elif rid in normal_only_resident_ids:
        n_notes = random.randint(6, 10)
        note_pool_weighted = NORMAL_NOTES
    else:
        n_notes = random.randint(4, 8)
        note_pool_weighted = NORMAL_NOTES * 4 + CONCERNING_NOTES  # general population, mostly normal, occasional noise

    for _ in range(n_notes):
        d = start + timedelta(days=random.randint(0, 210))
        fmt = random.choice(date_formats)
        obs_rows.append({
            "obs_id": f"OBS-{obs_counter:05d}",
            "obs_date": d.strftime(fmt),
            "patient_id": rid,  # NOTE: named differently than resident_registry's `resident_id`
            "shift": random.choice(shift_labels_mixed),
            "caregiver_id": f"CG-{random.randint(1, 25):03d}",
            "note_text": random.choice(note_pool_weighted),
        })
        obs_counter += 1

obs_df = spark.createDataFrame(obs_rows)
obs_df.write.mode("overwrite").option("header", True).csv(f"{LAKE_PATH}/caregiver_observations.csv")
print(f"Wrote {len(obs_rows)} caregiver observations")
print(f"Scripted 'concerning' residents (eval ground truth): {sorted(concerning_resident_ids)}")
print(f"Scripted 'normal-only' residents (eval ground truth): {sorted(normal_only_resident_ids)}")

# COMMAND ----------

print("All 3 raw sources created under:", LAKE_PATH)
print("Save the two ID lists above — eval/risk_eval_residents.json should match them")
print("(the repo ships with a fixed random seed so re-running this cell reproduces the same lists).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Medication administration (Excel) — a 3rd join-key naming variant, proves the
# MAGIC generic ingestion layer (`src/ingestion.py`) handles Excel, not just CSV/JSON/Parquet.
# MAGIC Uses `resident` as the key name — different from both `patient_id` (observations) and
# MAGIC `resident_id` (registry, vitals) — and a fully-spelled-out date format.

# COMMAND ----------

# MAGIC %pip install openpyxl

# COMMAND ----------

import pandas as pd

medications = ["Metformin", "Lisinopril", "Atorvastatin", "Levothyroxine", "Amlodipine",
               "Omeprazole", "Losartan", "Gabapentin", "Sertraline", "Donepezil"]

med_rows = []
med_id = 1
for r in residents:
    n_doses = random.randint(3, 6)
    for _ in range(n_doses):
        d = date(2026, 1, 1) + timedelta(days=random.randint(0, 210))
        med_rows.append({
            "med_log_id": f"MED-{med_id:05d}",
            "resident": r["resident_id"],  # yet another name for the same join key
            "med_date": d.strftime("%B %d, %Y"),  # e.g. "March 14, 2026" — a 4th date format
            "medication_name": random.choice(medications),
            "dosage_mg": random.choice([5, 10, 20, 25, 50, 100]),
            "administered_by": f"CG-{random.randint(1, 25):03d}",
        })
        med_id += 1

med_pdf = pd.DataFrame(med_rows)
# Write directly to the Volume path with plain Python file I/O — Volumes support normal
# file writes, unlike /tmp (which hits LocalFilesystemAccessDeniedException on this cluster
# type, as seen earlier in this project when using dbutils.fs.cp from a /tmp local path).
med_pdf.to_excel(f"{LAKE_PATH}/medication_administration.xlsx", index=False, engine="openpyxl")
print(f"Wrote {len(med_rows)} medication administration records to medication_administration.xlsx")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Shift handoff log (plain text) — facility-level narrative notes, not keyed to a
# MAGIC single resident. Proves the ingestion layer's plain-text path, and is a realistic
# MAGIC example of a source that WON'T cleanly map to the canonical per-resident schema —
# MAGIC good for testing that schema mapping correctly flags it rather than forcing a fit.

# COMMAND ----------

units = ["Memory Care", "Assisted Living", "Skilled Nursing"]
handoff_templates = [
    "med pass complete, no incidents to report.",
    "one resident had a minor fall risk near the dining room, monitored, no injury.",
    "family visiting hours ran long, all residents settled by 9pm.",
    "new activity schedule posted, residents responded well to trivia session.",
    "kitchen short-staffed, dinner service delayed 20 minutes, no complaints.",
]

handoff_lines = []
for _ in range(40):
    d = date(2026, 1, 1) + timedelta(days=random.randint(0, 210))
    handoff_lines.append(f"{d.isoformat()} | {random.choice(units)} Unit | Handoff: {random.choice(handoff_templates)}")

# Direct write to the Volume path — same reasoning as the Excel write above.
with open(f"{LAKE_PATH}/shift_handoff_log.txt", "w") as f:
    f.write("\n".join(handoff_lines))
print(f"Wrote {len(handoff_lines)} lines to shift_handoff_log.txt")
