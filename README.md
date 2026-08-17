# Care Facility Data Consolidation + Early-Warning POC

**All data in this project is entirely synthetic — no real residents, no real facility,
no real caregiver notes.** This is a demo built to explore how a data platform for senior
care facilities could combine messy multi-source consolidation with two AI-assisted
agents: population-level analytics (NL-to-SQL) and per-resident pattern detection.

## Important scope note

The early-warning agent in this project is a **pattern-detection triage aid for care
staff — not a diagnostic tool.** It never claims a diagnosis. Every output explicitly
frames findings as "a pattern that may warrant review by qualified clinical staff,"
never a medical conclusion. This mirrors how real clinical-adjacent software is scoped:
flag-for-human-review, not decide. See `src/risk_flagging.py` for the system prompt
that enforces this.

This POC merges and extends two prior projects:
- [databricks-ai-poc](https://github.com/ryanpark123/databricks-ai-poc) — single-table
  data quality agent + NL-to-SQL
- [lake-consolidation-poc](https://github.com/ryanpark123/lake-consolidation-poc) —
  multi-source schema mapping + multi-table NL-to-SQL

## The 5 messy sources

- **`caregiver_observations.csv`** — free-text shift notes, mixed shift-label casing
  (`Morning`/`morning`/`MORNING`), 3 mixed date formats
- **`patient_vitals.json`** — periodic vitals readings; a `fall_risk_score` field only
  exists on records after a certain date (simulates a new assessment tool rollout)
- **`resident_registry.parquet`** — demographic/facility data using `resident_id`, while
  the observations source calls the same person `patient_id`
- **`medication_administration.xlsx`** — Excel, with a *third* naming variant for the same
  join key (`resident`), and a fully-spelled-out date format (`"March 14, 2026"`)
- **`shift_handoff_log.txt`** — plain-text facility-level notes, not keyed to a resident
  at all — a deliberate test that schema mapping flags this rather than forcing a fit

## How Databricks fits in

Two parallel implementations of the same pipeline:
- **`frontend/app.py`** (Streamlit + pandas + DuckDB) — a fast local demo, no infrastructure.
- **`notebooks/`** (PySpark + Delta Lake + Unity Catalog) — the actual production target.
  Databricks is what the local demo can't provide: distributed processing at real scale
  (millions of notes across many facilities, not hundreds), Delta Lake's versioned/ACID
  table storage, Unity Catalog access control and audit logging (who touched which
  resident's data, when — essential once this touches real data), scheduled Jobs (the
  "batch scan all residents nightly" pattern in notebook `04` is exactly what a Databricks
  Job would automate), and proper secrets management via Secret Scopes.

## Any file type — the generic ingestion layer

Real care facilities export data in whatever format their existing systems happen to
produce. `src/ingestion.py` auto-detects file type by extension and loads any of the
following into the same downstream pipeline, with no per-format special-casing needed
elsewhere: **CSV, TSV, JSON/JSONL, Parquet, Excel (.xlsx/.xls), and plain text (.txt)**.
Structured formats load as Spark DataFrames; plain text loads as one row per line under
a `raw_text` column, ready for the same free-text handling already used for caregiver
notes. Formats needing specialized extraction first (scanned PDFs requiring OCR, images,
audio) aren't handled yet — documented as an explicit limitation rather than silently
failing.

This is demonstrated two ways:
- **In Databricks** — the medication (Excel) and handoff log (text) sources above, loaded
  through the exact same `load_any()` function as the CSV/JSON/Parquet sources.
- **In the local demo** — a "6️⃣ Upload any file" tab where you can drop in any CSV, JSON,
  Parquet, Excel, or text file live and watch Claude propose how it maps to the canonical
  schema, on the spot.

## Pipeline

1. **Schema mapping (`src/schema_mapper.py`)** — Claude proposes a canonical field mapping
   and identifies the `patient_id` ↔ `resident_id` join key despite the different names.
2. **Consolidation (`src/consolidation.py`)** — deterministic PySpark: parses mixed date
   formats, normalizes shift casing, builds `resident_360` (observations + registry) and
   a separate `vitals_clean` table.
3. **Consolidation quality report (`src/quality_report.py`)** — plain-English report on
   join match rates — about data pipeline quality, not patient clinical status.
4. **Multi-table NL query (`src/nl_to_sql_multi.py`)** — ask aggregate/population-level
   questions across the 3 cleaned tables; self-corrects on SQL errors.
5. **Early-warning agent (`src/risk_flagging.py`)** — the core new capability. Reads a
   resident's recent notes + vitals trend, grounded in paraphrased general categories of
   change (`src/reference_knowledge.py`, informed by public NIA/CDC health-education
   material, not clinical guidance), and flags a risk level + category for staff review.
6. **Eval harness (`eval/`)** — two evals:
   - 15 multi-table SQL questions scored against ground-truth SQL
   - The early-warning agent scored against 20 scripted residents (10 with a realistic
     concerning note pattern, 10 with only normal notes) — a sensitivity/specificity-style
     eval, since "does the AI feature actually work" matters more here than almost
     anywhere else in the product.

## Repo structure
```
care-signal-poc/
├── README.md
├── requirements.txt / .env.example / .gitignore
├── src/
│   ├── claude_client.py
│   ├── ingestion.py               # generic multi-format loader (CSV/TSV/JSON/Parquet/Excel/text)
│   ├── schema_mapper.py
│   ├── consolidation.py
│   ├── quality_report.py
│   ├── nl_to_sql_multi.py
│   ├── risk_flagging.py          # the early-warning agent
│   └── reference_knowledge.py    # paraphrased grounding context
├── notebooks/
│   ├── 00_generate_sample_sources.py
│   ├── 01_schema_mapping.py
│   ├── 02_consolidate_pipeline.py
│   ├── 03_nl_query_multi_table.py
│   ├── 04_risk_flagging_agent.py
│   └── 05_run_eval.py
├── eval/
│   ├── eval_questions.json           # 15 multi-table SQL questions
│   ├── risk_eval_residents.json      # labeled ground truth for the early-warning eval
│   └── run_eval.py
└── frontend/
    ├── app.py                        # Streamlit demo (DuckDB-backed, no Databricks needed)
    └── requirements.txt
```

## Setup (Databricks)

1. Get an Anthropic API key at console.anthropic.com.
2. Store it as a secret: `databricks secrets create-scope claude-poc` then
   `databricks secrets put-secret claude-poc anthropic_api_key`.
3. Create a Unity Catalog Volume for the raw lake files (Free Edition disables the
   legacy DBFS root): `CREATE VOLUME IF NOT EXISTS workspace.default.care_signal_poc;`
4. Push this repo to GitHub, connect via **Workspace → Create → Git folder**.
5. Update the `sys.path.append(...)` paths in each notebook to your workspace path.
6. Run notebooks in order: `00` → `01` → `02` → `03` → `04` → `05`.

## Live demo (no Databricks needed)

```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
```
5 tabs: raw sources → AI schema mapping → consolidate → multi-table query → early-warning
agent (pick a resident, or scan a batch). Same deterministic sample-data generation as the
notebooks, so the eval ground truth applies identically here.

## Why the eval matters more here than in a typical POC

For a healthcare-adjacent product, "does the AI feature actually work" isn't optional
polish — it's the whole pitch. The risk-flagging eval measures sensitivity (did it catch
the residents with a real scripted pattern) and specificity (did it leave the normal
residents alone) against known ground truth, which is the right way to think about
evaluating this kind of feature before it goes anywhere near real staff workflows.
