"""
Streamlit demo for the care facility data consolidation + early-warning POC.

ALL DATA IS SYNTHETIC. No real residents, no real facility, no real caregiver notes.
The risk-flagging agent is a pattern-detection triage aid for staff, NOT a diagnostic
tool — see the framing throughout the UI and in RISK_SYSTEM_PROMPT below.

Runs the same pipeline as the Databricks notebooks (schema mapping, consolidation,
multi-table NL query, risk-flagging) against local sample data via DuckDB instead of
Spark, so it's demoable on a laptop in seconds. ../notebooks/ is the real deployment
target (Spark, Delta tables, Databricks secrets).

Run with:
    streamlit run app.py
"""

import os
import re
import json
import random
from datetime import date, timedelta

import streamlit as st
import pandas as pd
import duckdb
from anthropic import Anthropic

st.set_page_config(page_title="Care Facility Data + Early-Warning Demo", page_icon="🏥", layout="wide")

MODEL = "claude-sonnet-4-6"
MAX_RETRIES = 3

CANONICAL_SCHEMA_DESCRIPTION = """
Canonical unified schema (a "resident_360" style table):
- resident_id, resident_name, age, care_unit, room_number, admission_date
- obs_id, obs_date, shift, caregiver_id, note_text
- vitals_recorded_at, heart_rate, blood_pressure_systolic, blood_pressure_diastolic,
  weight_lbs, sleep_hours, fall_risk_score (nullable — only exists after a certain date)
"""

REFERENCE_CATEGORIES = """
General categories of change in older adults that care staff commonly watch for
(for context only — this is not a diagnostic checklist):
1. Memory/repetition changes — asking the same question repeatedly in a short window.
2. Disorientation — confusion about time, place, or familiar surroundings.
3. Word-finding / language difficulty — noticeably more trouble than typical for that person.
4. Misplacing items or trouble retracing steps.
5. Withdrawal or mood/personality change — new irritability, apathy, or pulling back
   from usually-enjoyed activities.
6. Difficulty with familiar tasks — needing more help than usual with routine activities.
7. Physical changes worth noting — new unsteadiness/falls, appetite or sleep shifts.
A single instance is usually not significant; what matters is a recurring pattern or a
real change from that person's baseline.
"""

# --------------------------------------------------------------------------
# Sample data generation (pandas version of notebooks/00_generate_sample_sources.py)
# Uses the SAME deterministic resident-ID slicing as the notebook so the eval ground
# truth (risk_eval_residents.json) matches exactly regardless of implementation.
# --------------------------------------------------------------------------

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


@st.cache_data
def generate_sources(seed: int = 11):
    random.seed(seed)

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
    registry_df = pd.DataFrame(residents)

    resident_ids = [r["resident_id"] for r in residents]
    FALL_RISK_TOOL_ROLLOUT = date(2026, 4, 1)

    vitals_rows = []
    for r in residents:
        n_readings = random.randint(6, 10)
        base_sleep = random.uniform(6.0, 8.0)
        for _ in range(n_readings):
            recorded = date(2026, 1, 1) + timedelta(days=random.randint(0, 210))
            row = {
                "resident_id": r["resident_id"], "vitals_recorded_at": recorded.isoformat(),
                "heart_rate": random.randint(58, 92),
                "blood_pressure_systolic": random.randint(105, 145),
                "blood_pressure_diastolic": random.randint(65, 90),
                "weight_lbs": round(random.uniform(110, 210), 1),
                "sleep_hours": round(max(2.0, base_sleep + random.uniform(-1.5, 1.5)), 1),
                "fall_risk_score": random.randint(1, 10) if recorded >= FALL_RISK_TOOL_ROLLOUT else None,
            }
            vitals_rows.append(row)
    vitals_df = pd.DataFrame(vitals_rows)

    shift_labels_mixed = ["Morning", "morning", "MORNING", "Afternoon", "afternoon", "Evening", "Night", "night"]
    date_formats = ["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"]

    # Deterministic (not random.sample) so this matches eval/risk_eval_residents.json exactly.
    concerning_resident_ids = set(resident_ids[0:10])
    normal_only_resident_ids = set(resident_ids[10:20])

    obs_rows = []
    obs_counter = 1
    start = date(2026, 1, 1)
    for r in residents:
        rid = r["resident_id"]
        if rid in concerning_resident_ids:
            n_notes = random.randint(8, 12)
            pool = CONCERNING_NOTES * 3 + NORMAL_NOTES
        elif rid in normal_only_resident_ids:
            n_notes = random.randint(6, 10)
            pool = NORMAL_NOTES
        else:
            n_notes = random.randint(4, 8)
            pool = NORMAL_NOTES * 4 + CONCERNING_NOTES
        for _ in range(n_notes):
            d = start + timedelta(days=random.randint(0, 210))
            fmt = random.choice(date_formats)
            obs_rows.append({
                "obs_id": f"OBS-{obs_counter:05d}", "obs_date": d.strftime(fmt),
                "patient_id": rid, "shift": random.choice(shift_labels_mixed),
                "caregiver_id": f"CG-{random.randint(1, 25):03d}",
                "note_text": random.choice(pool),
            })
            obs_counter += 1
    obs_df = pd.DataFrame(obs_rows)

    return obs_df, vitals_df, registry_df


# --------------------------------------------------------------------------
# Cleaning (pandas version of src/consolidation.py)
# --------------------------------------------------------------------------

def _parse_mixed_date(s: str):
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"):
        try:
            return pd.to_datetime(s, format=fmt).date()
        except (ValueError, TypeError):
            continue
    return None


def clean_observations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["obs_date"] = df["obs_date"].apply(_parse_mixed_date)
    df["shift"] = df["shift"].str.strip().str.title()
    df = df.rename(columns={"patient_id": "resident_id"})
    return df[["obs_id", "obs_date", "resident_id", "shift", "caregiver_id", "note_text"]]


def clean_vitals(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy()


def clean_registry(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy()


# --------------------------------------------------------------------------
# Claude helpers
# --------------------------------------------------------------------------

def detect_format(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower().lstrip(".")
    if ext == "csv":
        return "csv"
    if ext == "tsv":
        return "tsv"
    if ext in ("json", "jsonl", "ndjson"):
        return "json"
    if ext == "parquet":
        return "parquet"
    if ext in ("xlsx", "xls"):
        return "excel"
    if ext in ("txt", "log"):
        return "text"
    return "unknown"


def load_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, str]:
    """Load a Streamlit-uploaded file of any supported type into a pandas DataFrame.
    Mirrors src/ingestion.py's format-detection logic for the Databricks/Spark version."""
    fmt = detect_format(uploaded_file.name)
    uploaded_file.seek(0)

    if fmt == "csv":
        return pd.read_csv(uploaded_file), fmt
    if fmt == "tsv":
        return pd.read_csv(uploaded_file, sep="\t"), fmt
    if fmt == "json":
        try:
            return pd.read_json(uploaded_file, lines=True), fmt
        except ValueError:
            uploaded_file.seek(0)
            return pd.read_json(uploaded_file), fmt
    if fmt == "parquet":
        return pd.read_parquet(uploaded_file), fmt
    if fmt == "excel":
        return pd.read_excel(uploaded_file, engine="openpyxl"), fmt
    if fmt == "text":
        lines = uploaded_file.read().decode("utf-8").splitlines()
        return pd.DataFrame({"raw_text": lines}), fmt

    raise ValueError(f"Unsupported file type: {uploaded_file.name}")


def propose_mapping_for_upload(client, source_name, df):
    columns = [{"name": c, "type": str(t)} for c, t in df.dtypes.items()]
    sample_rows = json.loads(df.head(5).to_json(orient="records", date_format="iso"))
    summary = {"source": source_name, "columns": columns, "sample_rows": sample_rows}
    user_prompt = f"New source to map:\n\n{json.dumps(summary, indent=2, default=str)}"
    return ask_claude_json(client, SCHEMA_MAPPING_SYSTEM, user_prompt)


def get_client(api_key: str) -> Anthropic:
    return Anthropic(api_key=api_key)


def ask_claude(client, system, user_prompt, model=MODEL, max_tokens=2000):
    r = client.messages.create(model=model, max_tokens=max_tokens, system=system,
                                messages=[{"role": "user", "content": user_prompt}])
    return "".join(b.text for b in r.content if b.type == "text")


def ask_claude_json(client, system, user_prompt, model=MODEL):
    raw = ask_claude(client, system, user_prompt, model)
    cleaned = re.sub(r"^```json|^```|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    return json.loads(cleaned)


def escape_dollars(text: str) -> str:
    return text.replace("$", "\\$")


SCHEMA_MAPPING_SYSTEM = f"""You are a data engineer reconciling schemas from multiple messy sources for
a senior care facility. {CANONICAL_SCHEMA_DESCRIPTION}

Return ONLY a JSON object (no markdown fences) with this shape:
{{
  "sources": {{"<source_name>": {{"field_mapping": {{"<raw_field>": "<canonical_field_or_null>"}}, "notes": ["..."]}}}},
  "join_keys": [{{"left_source": "<s>", "left_field": "<f>", "right_source": "<s>", "right_field": "<f>",
                  "confidence": "high|medium|low", "reasoning": "<short reason>"}}],
  "flagged_for_review": ["..."]
}}
Only include join_keys you're confident represent the same real-world entity across sources."""


def propose_schema_mapping(client, obs_df, vitals_df, registry_df):
    def summary(name, df):
        return {"source": name, "columns": [{"name": c, "type": str(t)} for c, t in df.dtypes.items()],
                "sample_rows": json.loads(df.head(5).to_json(orient="records", date_format="iso"))}
    sources = [summary("caregiver_observations", obs_df), summary("patient_vitals", vitals_df),
               summary("resident_registry", registry_df)]
    user_prompt = "Sources:\n\n" + "\n\n".join(json.dumps(s, indent=2, default=str) for s in sources)
    return ask_claude_json(client, SCHEMA_MAPPING_SYSTEM, user_prompt)


def generate_quality_report(client, mapping, match_rates):
    system = ("You are a data platform engineer summarizing a data consolidation job for a care "
              "facility's data team. Start with 'Severity: Low/Medium/High' based on join match "
              "rates, then 2-4 findings citing numbers, then 1-3 next steps. This is about DATA "
              "PIPELINE quality, not patient clinical status. No fluff.")
    user_prompt = (f"Schema mapping:\n{json.dumps(mapping, indent=2, default=str)}\n\n"
                    f"Match-rate stats:\n{json.dumps(match_rates, indent=2, default=str)}\n\nWrite the report now.")
    return ask_claude(client, system, user_prompt)


DISALLOWED = re.compile(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|MERGE|GRANT|REVOKE)\b", re.IGNORECASE)
SQL_SYSTEM = ("You translate plain-English questions into a single DuckDB SQL query that may join "
              "multiple tables. Only use the tables/columns given. Always include LIMIT (max 200). "
              "Return ONLY raw SQL, no commentary. Aggregate/statistical querying only — never single "
              "out one identifiable resident's health status.")


def clean_sql(raw):
    return re.sub(r"^```sql|```$", "", raw.strip(), flags=re.IGNORECASE).strip()


def generate_sql_with_retry(client, con, question, schema_description):
    attempts = []
    sql = clean_sql(ask_claude(client, SQL_SYSTEM, f"{schema_description}\n\nQuestion: {question}\n\nSQL query:"))
    for attempt_num in range(1, MAX_RETRIES + 1):
        try:
            if DISALLOWED.search(sql):
                raise ValueError("Failed read-only safety check.")
            result_df = con.execute(sql).fetchdf()
            attempts.append({"attempt": attempt_num, "sql": sql, "status": "success"})
            return {"sql": sql, "result": result_df, "attempts": attempts, "success": True}
        except Exception as e:  # noqa: BLE001
            err = str(e).split("\n")[0][:500]
            attempts.append({"attempt": attempt_num, "sql": sql, "status": "error", "error": err})
            if attempt_num == MAX_RETRIES:
                break
            retry_prompt = (f"{schema_description}\n\nQuestion: {question}\n\nPrevious SQL failed:\n{sql}\n\n"
                             f"Error:\n{err}\n\nFix the query and return ONLY the corrected raw SQL.")
            sql = clean_sql(ask_claude(client, SQL_SYSTEM, retry_prompt))
    return {"sql": sql, "result": None, "attempts": attempts, "success": False}


def explain_results(client, question, sql, preview):
    system = ("You explain SQL query results to a non-technical stakeholder in 2-4 sentences. "
              "Be concrete: cite actual numbers. No SQL jargon.")
    user_prompt = f"Question: {question}\n\nSQL: {sql}\n\nResults: {json.dumps(preview, default=str)}\n\nExplain:"
    return ask_claude(client, system, user_prompt)


RISK_SYSTEM_PROMPT = f"""You are a pattern-detection assistant for senior care facility staff.
Your ONLY job is to help staff notice patterns across many caregiver notes that a person reading
one note at a time might miss — you are NOT a diagnostic tool and must never behave like one.

{REFERENCE_CATEGORIES}

STRICT RULES:
- NEVER state or imply a specific diagnosis (e.g. never say "this resident has dementia").
- NEVER present your output as a medical conclusion — frame everything as "a pattern that may
  warrant review by qualified clinical staff."
- Base your assessment ONLY on the notes and vitals actually provided.
- A single unusual note is usually not significant; look for a recurring pattern or a real change.
- If there's no meaningful pattern, say so plainly (risk_level "None" or "Low").

Return ONLY a JSON object (no markdown fences) with this shape:
{{
  "risk_level": "None" | "Low" | "Medium" | "High",
  "category": "<memory/repetition, disorientation, language, misplacing items, mood/behavior change, task difficulty, physical/vitals, or none>",
  "supporting_observations": ["<short paraphrase of 1-3 notes that informed this>"],
  "recommended_next_step": "<specific, cautious next step for staff — never a treatment or diagnosis>",
  "reasoning": "<1-2 sentences on why this level>"
}}"""


def summarize_vitals_trend(vitals: list[dict]) -> dict:
    if not vitals:
        return {"reading_count": 0}
    sorted_v = sorted(vitals, key=lambda v: str(v.get("vitals_recorded_at", "")))
    sleep_values = [v["sleep_hours"] for v in sorted_v if v.get("sleep_hours") is not None and pd.notna(v.get("sleep_hours"))]
    fall_scores = [(v.get("vitals_recorded_at"), v["fall_risk_score"]) for v in sorted_v
                   if v.get("fall_risk_score") is not None and pd.notna(v.get("fall_risk_score"))]
    summary = {"reading_count": len(sorted_v)}
    if sleep_values:
        recent = sleep_values[-3:]
        earlier = sleep_values[:-3] if len(sleep_values) > 3 else sleep_values
        summary["recent_avg_sleep_hours"] = round(sum(recent) / len(recent), 1)
        summary["earlier_avg_sleep_hours"] = round(sum(earlier) / len(earlier), 1) if earlier else None
    if fall_scores:
        summary["latest_fall_risk_score"] = fall_scores[-1][1]
    return summary


def assess_resident(client, resident_id, resident_name, notes, vitals):
    vitals_summary = summarize_vitals_trend(vitals)
    notes_sorted = sorted(notes, key=lambda n: str(n.get("obs_date", "")), reverse=True)[:15]
    user_prompt = (
        f"Resident: {resident_name} (ID: {resident_id})\n\nRecent caregiver notes (most recent first):\n"
        + "\n".join(f"- [{n.get('obs_date','?')}, {n.get('shift','?')} shift] {n.get('note_text','')}" for n in notes_sorted)
        + f"\n\nVitals trend summary:\n{json.dumps(vitals_summary, indent=2, default=str)}\n\n"
        "Assess this resident now, following the rules above."
    )
    result = ask_claude_json(client, RISK_SYSTEM_PROMPT, user_prompt)
    result["resident_id"] = resident_id
    result["resident_name"] = resident_name
    return result


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

st.title("🏥 Care Facility Data Consolidation + Early-Warning Demo")
st.warning(
    "**All data below is entirely synthetic — no real residents, no real facility.** "
    "The early-warning agent is a pattern-detection triage aid for staff, not a diagnostic "
    "tool: it never states a diagnosis, only flags patterns for review by qualified clinical staff."
)
st.caption(
    "Three messy sources (CSV, JSON with a mid-stream schema change, Parquet with a mismatched "
    "join key) get reconciled by Claude, cleaned by a deterministic pipeline, then queried and "
    "monitored by two agents. DuckDB-backed for an instant local demo — see `../notebooks/` for "
    "the Spark/Databricks version."
)

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input("Anthropic API key", value=os.environ.get("ANTHROPIC_API_KEY", ""), type="password")
    st.divider()
    st.markdown(
        "**The 3 messy sources**\n\n"
        "- `caregiver_observations` (CSV): mixed shift-label casing, mixed date formats\n"
        "- `patient_vitals` (JSON): `fall_risk_score` only exists after a certain date\n"
        "- `resident_registry` (Parquet): uses `resident_id`, observations use `patient_id`\n\n"
        "[Full repo & Databricks notebooks →](https://github.com/ryanpark123/care-signal-poc)"
    )

obs_raw, vitals_raw, registry_raw = generate_sources()

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["1️⃣ Raw sources", "2️⃣ Schema mapping", "3️⃣ Consolidate", "4️⃣ Query", "5️⃣ Early-warning agent", "6️⃣ Upload any file"]
)

with tab1:
    st.subheader("The 3 raw, messy sources")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**`caregiver_observations.csv`**")
        st.caption("Mixed date formats, mixed-case shifts")
        st.dataframe(obs_raw.head(8), use_container_width=True)
    with c2:
        st.markdown("**`patient_vitals.json`**")
        st.caption("`fall_risk_score` only on newer rows")
        st.dataframe(vitals_raw.head(8), use_container_width=True)
    with c3:
        st.markdown("**`resident_registry.parquet`**")
        st.caption("Uses `resident_id`, observations use `patient_id`")
        st.dataframe(registry_raw.head(8), use_container_width=True)

with tab2:
    st.subheader("Ask Claude to propose the schema mapping")
    if st.button("Run schema mapping", type="primary", disabled=not api_key):
        with st.spinner("Analyzing schemas..."):
            client = get_client(api_key)
            st.session_state["mapping"] = propose_schema_mapping(client, obs_raw, vitals_raw, registry_raw)

    if "mapping" in st.session_state:
        mapping = st.session_state["mapping"]
        found = any({jk.get("left_field"), jk.get("right_field")} == {"patient_id", "resident_id"}
                     for jk in mapping.get("join_keys", []))
        if found:
            st.success("✓ Correctly identified `patient_id` (observations) ↔ `resident_id` (registry) as the same join key.")
        st.markdown("**Identified join keys:**")
        for jk in mapping.get("join_keys", []):
            st.write(f"- `{jk['left_source']}.{jk['left_field']}` ↔ `{jk['right_source']}.{jk['right_field']}` "
                      f"(confidence: {jk.get('confidence','?')}) — {jk.get('reasoning','')}")
        if mapping.get("flagged_for_review"):
            st.markdown("**Flagged for human review:**")
            for item in mapping["flagged_for_review"]:
                st.warning(item)
        with st.expander("Full mapping JSON"):
            st.json(mapping)
    elif not api_key:
        st.info("Enter your Anthropic API key in the sidebar to run this.")

with tab3:
    st.subheader("Clean + consolidate")
    if st.button("Run consolidation", type="primary", disabled=not api_key):
        with st.spinner("Cleaning and joining..."):
            observations_clean = clean_observations(obs_raw)
            vitals_clean = clean_vitals(vitals_raw)
            registry_clean = clean_registry(registry_raw)
            unified = observations_clean.merge(registry_clean, on="resident_id", how="left")

            total = len(unified)
            match_rates = {"total_rows": total,
                            "unmatched_resident_rate": round(unified["resident_name"].isna().sum() / total, 4)}
            st.session_state["unified"] = unified
            st.session_state["observations_clean"] = observations_clean
            st.session_state["vitals_clean"] = vitals_clean
            st.session_state["registry_clean"] = registry_clean
            st.session_state["match_rates"] = match_rates

            if "mapping" in st.session_state:
                client = get_client(api_key)
                st.session_state["quality_report"] = generate_quality_report(client, st.session_state["mapping"], match_rates)

    if "unified" in st.session_state:
        mr = st.session_state["match_rates"]
        c1, c2 = st.columns(2)
        c1.metric("Total observations", f"{mr['total_rows']:,}")
        c2.metric("Unmatched resident", f"{mr['unmatched_resident_rate']*100:.1f}%")
        if "quality_report" in st.session_state:
            st.markdown(escape_dollars(st.session_state["quality_report"]))
        st.dataframe(st.session_state["unified"].head(20), use_container_width=True)
    elif not api_key:
        st.info("Enter your Anthropic API key in the sidebar to run this.")

with tab4:
    st.subheader("Ask a question across the consolidated data")
    if "observations_clean" not in st.session_state:
        st.info("Run consolidation in the previous tab first.")
    else:
        con = duckdb.connect(database=":memory:")
        con.register("observations_clean", st.session_state["observations_clean"])
        con.register("vitals_clean", st.session_state["vitals_clean"])
        con.register("registry_clean", st.session_state["registry_clean"])

        st.write("Try: *\"What is the average sleep hours by care unit?\"* or *\"How many observations were logged during the Night shift?\"*")
        question = st.text_input("Your question", placeholder="What is the average sleep hours by care unit?")

        if st.button("Ask", type="primary", disabled=not api_key or not question):
            client = get_client(api_key)
            schema_description = (
                "Table `observations_clean`: obs_id, obs_date, resident_id, shift, caregiver_id, note_text\n"
                "Table `vitals_clean`: resident_id, vitals_recorded_at, heart_rate, blood_pressure_systolic, "
                "blood_pressure_diastolic, weight_lbs, sleep_hours, fall_risk_score\n"
                "Table `registry_clean`: resident_id, resident_name, age, care_unit, room_number, admission_date"
            )
            with st.spinner("Generating and running SQL..."):
                outcome = generate_sql_with_retry(client, con, question, schema_description)

            n = len(outcome["attempts"])
            if outcome["success"]:
                st.success("Succeeded on the first attempt." if n == 1 else f"Self-corrected after {n-1} error(s).")
                st.code(outcome["sql"], language="sql")
                st.dataframe(outcome["result"], use_container_width=True)
                with st.spinner("Explaining..."):
                    preview = outcome["result"].head(20).to_dict(orient="records")
                    explanation = explain_results(client, question, outcome["sql"], preview)
                    st.markdown(f"**In plain English:** {escape_dollars(explanation)}")
            else:
                st.error("Could not produce a working query after all retries.")
                for a in outcome["attempts"]:
                    st.code(a["sql"], language="sql")
                    if a["status"] == "error":
                        st.caption(f"Error: {a['error']}")

with tab5:
    st.subheader("Early-warning agent")
    st.caption(
        "Pattern-detection triage aid — reads a resident's recent notes + vitals trend and flags "
        "patterns for staff to review. Never a diagnosis."
    )
    if "observations_clean" not in st.session_state:
        st.info("Run consolidation in tab 3 first.")
    else:
        registry_clean = st.session_state["registry_clean"]
        observations_clean = st.session_state["observations_clean"]
        vitals_clean = st.session_state["vitals_clean"]

        resident_options = dict(zip(registry_clean["resident_id"], registry_clean["resident_name"]))
        col_a, col_b = st.columns([2, 1])
        with col_a:
            selected_id = st.selectbox(
                "Select a resident",
                options=list(resident_options.keys()),
                format_func=lambda rid: f"{resident_options[rid]} ({rid})",
            )
        with col_b:
            st.write("")
            st.write("")
            assess_clicked = st.button("Assess this resident", type="primary", disabled=not api_key)

        if assess_clicked:
            client = get_client(api_key)
            notes = observations_clean[observations_clean["resident_id"] == selected_id].to_dict(orient="records")
            vitals = vitals_clean[vitals_clean["resident_id"] == selected_id].to_dict(orient="records")
            with st.spinner("Assessing..."):
                result = assess_resident(client, selected_id, resident_options[selected_id], notes, vitals)

            level = result["risk_level"]
            color = {"None": "🟢", "Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(level, "⚪")
            st.markdown(f"### {color} Risk level: {level} — {result.get('category', '')}")
            st.markdown(f"**Reasoning:** {escape_dollars(result.get('reasoning',''))}")
            if result.get("supporting_observations"):
                st.markdown("**Supporting observations:**")
                for obs in result["supporting_observations"]:
                    st.write(f"- {obs}")
            st.markdown(f"**Recommended next step:** {escape_dollars(result.get('recommended_next_step',''))}")

            with st.expander("Notes considered"):
                st.dataframe(pd.DataFrame(notes)[["obs_date", "shift", "note_text"]], use_container_width=True)

        st.divider()
        st.caption("Or scan a sample of residents at once (simulates a nightly batch scan):")
        if st.button("Scan first 15 residents", disabled=not api_key):
            client = get_client(api_key)
            sample_ids = registry_clean["resident_id"].head(15).tolist()
            flagged = []
            progress = st.progress(0, text="Scanning...")
            for i, rid in enumerate(sample_ids):
                notes = observations_clean[observations_clean["resident_id"] == rid].to_dict(orient="records")
                vitals = vitals_clean[vitals_clean["resident_id"] == rid].to_dict(orient="records")
                result = assess_resident(client, rid, resident_options[rid], notes, vitals)
                if result["risk_level"] in ("Medium", "High"):
                    flagged.append(result)
                progress.progress((i + 1) / len(sample_ids), text=f"Scanning... {i+1}/{len(sample_ids)}")
            progress.empty()

            st.write(f"Scanned {len(sample_ids)} residents — **{len(flagged)} flagged for review**:")
            for r in flagged:
                color = {"Medium": "🟡", "High": "🔴"}.get(r["risk_level"], "⚪")
                st.markdown(f"{color} **{r['resident_name']}** ({r['resident_id']}) — {r['risk_level']}, {r['category']}")
                st.caption(f"Next step: {escape_dollars(r.get('recommended_next_step',''))}")

with tab6:
    st.subheader("Upload any file — proves the generic ingestion layer")
    st.caption(
        "Drop in a CSV, JSON, Parquet, Excel (.xlsx), or plain text (.txt) file — the same "
        "auto-detection logic used in the Databricks pipeline (`src/ingestion.py`) runs here. "
        "Claude then proposes how it would map into the canonical resident schema, the same "
        "step used for the 5 built-in sources."
    )

    uploaded = st.file_uploader(
        "Upload a file (.csv, .json, .parquet, .xlsx, .txt)",
        type=["csv", "json", "jsonl", "parquet", "xlsx", "xls", "txt"],
    )

    if uploaded is not None:
        try:
            df, fmt = load_uploaded_file(uploaded)
            st.success(f"Detected format: **{fmt}** — loaded {len(df):,} rows, {len(df.columns)} columns.")
            st.dataframe(df.head(10), use_container_width=True)

            if st.button("Propose schema mapping for this file", type="primary", disabled=not api_key):
                with st.spinner("Analyzing schema..."):
                    client = get_client(api_key)
                    mapping = propose_mapping_for_upload(client, uploaded.name, df)
                st.markdown("**Proposed field mapping:**")
                st.json(mapping)
        except Exception as e:  # noqa: BLE001
            st.error(f"Couldn't load this file: {e}")

    if not api_key:
        st.info("Enter your Anthropic API key in the sidebar to run schema mapping on an uploaded file.")
