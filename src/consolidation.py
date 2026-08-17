"""
Consolidation pipeline — deterministic Spark half of the project. Cleans the 3 raw
sources and joins observations + registry into a unified `resident_360` table.
Vitals stays as its own cleaned table (many readings per resident over time) rather
than being flattened into the join — both `resident_360` and `vitals_clean` are used
by the NL-to-SQL agent and the risk-flagging agent.
"""

from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DoubleType, IntegerType


def clean_observations(df: DataFrame) -> DataFrame:
    """Parse 3 mixed date formats, normalize shift-label casing, rename the
    mismatched join key (`patient_id` -> `resident_id`) to match the registry."""
    parsed_date = F.coalesce(
        F.expr("try_to_date(obs_date, 'yyyy-MM-dd')"),
        F.expr("try_to_date(obs_date, 'MM/dd/yyyy')"),
        F.expr("try_to_date(obs_date, 'dd-MMM-yyyy')"),
    )
    return (
        df.withColumn("obs_date", parsed_date)
        .withColumn("shift", F.initcap(F.trim(F.col("shift"))))
        .withColumnRenamed("patient_id", "resident_id")  # the AI-identified join-key mapping
        .select("obs_id", "obs_date", "resident_id", "shift", "caregiver_id", "note_text")
    )


def clean_vitals(df: DataFrame) -> DataFrame:
    """`fall_risk_score` only exists on rows recorded after the tool's rollout date —
    Spark's JSON reader already makes this a nullable column; we just make sure it's
    selected consistently even if entirely absent from a given read."""
    cols = df.columns
    fall_risk_col = F.col("fall_risk_score").cast(IntegerType()) if "fall_risk_score" in cols else F.lit(None).cast(IntegerType())

    return df.select(
        F.col("resident_id"),
        F.to_date("recorded_at").alias("vitals_recorded_at"),
        F.col("heart_rate").cast(IntegerType()).alias("heart_rate"),
        F.col("blood_pressure_systolic").cast(IntegerType()).alias("blood_pressure_systolic"),
        F.col("blood_pressure_diastolic").cast(IntegerType()).alias("blood_pressure_diastolic"),
        F.col("weight_lbs").cast(DoubleType()).alias("weight_lbs"),
        F.col("sleep_hours").cast(DoubleType()).alias("sleep_hours"),
        fall_risk_col.alias("fall_risk_score"),
    )


def clean_registry(df: DataFrame) -> DataFrame:
    return df.select(
        "resident_id", "resident_name",
        F.col("age").cast(IntegerType()).alias("age"),
        "care_unit", "room_number",
        F.to_date("admission_date").alias("admission_date"),
    )


def clean_medications(df: DataFrame) -> DataFrame:
    """Excel source: rename the 3rd join-key naming variant (`resident` -> `resident_id`),
    parse the fully-spelled-out date format ('March 14, 2026')."""
    return (
        df.withColumnRenamed("resident", "resident_id")
        .withColumn("med_administered_at", F.expr("try_to_date(med_date, 'MMMM d, yyyy')"))
        .withColumn("dosage_mg", F.col("dosage_mg").cast(IntegerType()))
        .select("med_log_id", "resident_id", "med_administered_at", "medication_name", "dosage_mg", "administered_by")
    )


def build_unified_table(obs_raw: DataFrame, vitals_raw: DataFrame, registry_raw: DataFrame) -> DataFrame:
    """Left-join observations -> registry into resident_360. Vitals stays separate
    (many time-series readings per resident) — see clean_vitals / vitals_clean table."""
    obs = clean_observations(obs_raw)
    registry = clean_registry(registry_raw)
    return obs.join(registry, on="resident_id", how="left")


def compute_match_rates(unified: DataFrame) -> dict:
    total = unified.count()
    unmatched_resident = unified.filter(F.col("resident_name").isNull()).count()

    def rate(n):
        return round(n / total, 4) if total else 0

    return {
        "total_rows": total,
        "unmatched_resident_count": unmatched_resident,
        "unmatched_resident_rate": rate(unmatched_resident),
    }
