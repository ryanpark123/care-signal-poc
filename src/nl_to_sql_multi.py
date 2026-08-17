"""
Multi-table Natural Language -> SQL Assistant for the care facility data. Same
self-correction retry pattern as prior POCs: Claude sees schemas for multiple
cleaned tables and decides which to join.
"""

import re
from claude_client import ask_claude

MAX_RETRIES = 3
DISALLOWED_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|MERGE|GRANT|REVOKE)\b", re.IGNORECASE
)
SQL_SYSTEM_PROMPT = (
    "You translate plain-English questions into a single Spark SQL query that may join "
    "multiple tables. Only use the tables and columns given — decide which tables to join "
    "and on what keys. Always include a LIMIT clause (max 200). Return ONLY the raw SQL, "
    "no markdown fences, no commentary. This is aggregate/statistical querying only — never "
    "generate a query that would single out one identifiable resident's health status."
)


def get_multi_table_schema_description(spark, table_names: list[str]) -> str:
    parts = []
    for name in table_names:
        df = spark.table(name)
        cols = ", ".join(f"{f.name} ({f.dataType.simpleString()})" for f in df.schema.fields)
        parts.append(f"Table `{name}`: {cols}")
    return "\n".join(parts)


def _clean_sql(raw: str) -> str:
    return re.sub(r"^```sql|```$", "", raw.strip(), flags=re.IGNORECASE).strip()


def generate_sql(client, question: str, schema_description: str) -> str:
    user_prompt = f"{schema_description}\n\nQuestion: {question}\n\nSQL query:"
    return _clean_sql(ask_claude(client, SQL_SYSTEM_PROMPT, user_prompt))


def generate_sql_with_retry(client, spark, question: str, schema_description: str) -> dict:
    attempts = []
    sql = generate_sql(client, question, schema_description)

    for attempt_num in range(1, MAX_RETRIES + 1):
        try:
            if DISALLOWED_KEYWORDS.search(sql):
                raise ValueError("Generated SQL failed the read-only safety check.")
            result_df = spark.sql(sql)
            result_df.take(1)
            attempts.append({"attempt": attempt_num, "sql": sql, "status": "success"})
            return {"sql": sql, "result": result_df, "attempts": attempts, "success": True}
        except Exception as e:  # noqa: BLE001
            error_msg = str(e).split("\n")[0][:500]
            attempts.append({"attempt": attempt_num, "sql": sql, "status": "error", "error": error_msg})
            if attempt_num == MAX_RETRIES:
                break
            retry_prompt = (
                f"{schema_description}\n\nQuestion: {question}\n\n"
                f"Your previous SQL attempt failed:\n{sql}\n\nError:\n{error_msg}\n\n"
                "Fix the query and return ONLY the corrected raw SQL."
            )
            sql = _clean_sql(ask_claude(client, SQL_SYSTEM_PROMPT, retry_prompt))

    return {"sql": sql, "result": None, "attempts": attempts, "success": False}


def explain_results(client, question: str, sql: str, preview: list[dict]) -> str:
    import json
    system = (
        "You explain SQL query results to a non-technical stakeholder in 2-4 sentences. "
        "Be concrete: cite actual numbers from the result preview. No SQL jargon."
    )
    user_prompt = (
        f"Original question: {question}\n\nSQL run: {sql}\n\n"
        f"Result preview: {json.dumps(preview, default=str)}\n\nExplain the answer:"
    )
    return ask_claude(client, system, user_prompt)
