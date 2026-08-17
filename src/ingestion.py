"""
Generic multi-format ingestion layer.

The startup's whole premise is pulling in "massive forms of data" from care facilities —
in reality that means whatever export format each facility's existing systems happen to
produce: CSV exports, JSON API dumps, Parquet from another data tool, Excel spreadsheets
(extremely common in smaller facilities), or plain-text logs/notes. Rather than hardcoding
a reader per source (as the earlier version of this pipeline did), this module auto-detects
file type by extension and loads ANY of them into a common shape: a Spark DataFrame for
structured formats, or a one-row-per-line DataFrame with a `raw_text` column for
unstructured text — both of which flow into the same downstream schema-mapping step.

Supported today: .csv, .tsv, .json, .jsonl, .parquet, .xlsx, .xls, .txt
Not supported (would need a specialized extraction step first): images, audio, scanned
PDFs requiring OCR. Left as a documented limitation rather than silently failing — see
`load_any`'s final else branch.
"""

import os
import pandas as pd
from pyspark.sql import DataFrame, SparkSession


def detect_format(path: str) -> str:
    """Return a short format tag based on file extension."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in ("csv",):
        return "csv"
    if ext in ("tsv",):
        return "tsv"
    if ext in ("json", "jsonl", "ndjson"):
        return "json"
    if ext in ("parquet",):
        return "parquet"
    if ext in ("xlsx", "xls"):
        return "excel"
    if ext in ("txt", "log"):
        return "text"
    return "unknown"


def load_any(spark: SparkSession, path: str) -> DataFrame:
    """Load any supported file type into a Spark DataFrame.

    Structured formats (csv/tsv/json/parquet) load directly via Spark's native readers.
    Excel loads via pandas+openpyxl (Spark has no built-in Excel reader) then converts to
    a Spark DataFrame. Plain text loads as one row per line under a `raw_text` column,
    ready to be handed to an LLM step for structuring, same pattern as the free-text
    caregiver notes already in this pipeline.
    """
    fmt = detect_format(path)

    if fmt == "csv":
        return spark.read.option("header", True).csv(path)
    if fmt == "tsv":
        return spark.read.option("header", True).option("sep", "\t").csv(path)
    if fmt == "json":
        return spark.read.json(path)
    if fmt == "parquet":
        return spark.read.parquet(path)
    if fmt == "excel":
        local_path = path.replace("dbfs:", "/dbfs") if path.startswith("dbfs:") else path
        pdf = pd.read_excel(local_path, engine="openpyxl")
        pdf = pdf.astype(str).where(pd.notna(pdf), None)  # normalize mixed types for clean Spark inference
        return spark.createDataFrame(pdf)
    if fmt == "text":
        return spark.read.text(path).withColumnRenamed("value", "raw_text")

    raise ValueError(
        f"Unsupported file type for '{path}' (detected format: {fmt}). "
        "Supported: csv, tsv, json/jsonl, parquet, xlsx/xls, txt. "
        "Formats needing extraction first (scanned PDFs, images, audio) aren't handled here."
    )


def describe_for_mapping(spark: SparkSession, source_name: str, path: str, sample_n: int = 5) -> dict:
    """Load a file and package its schema + sample rows for the AI schema-mapping step —
    the same shape schema_mapper.build_schema_summary expects, regardless of source format."""
    df = load_any(spark, path)
    return {
        "source": source_name,
        "detected_format": detect_format(path),
        "columns": [{"name": f.name, "type": f.dataType.simpleString()} for f in df.schema.fields],
        "sample_rows": [r.asDict() for r in df.limit(sample_n).collect()],
    }
