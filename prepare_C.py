"""
prepare_C.py
============
Clean and normalize Source C: Amazon Reviews 2023 (HuggingFace / McAuley-Lab).
Dataset: McAuley-Lab/Amazon-Reviews-2023  — domain: raw_meta_Books

Expected raw file: data/raw/source_C/books_meta.parquet
Output:            data/interim/C_clean.parquet

NOTE: The full Books meta is ~2GB. This script samples 200k rows by default
      for manageable capstone use. Adjust SAMPLE_SIZE to None for full data.
"""

import ast
import re
import pandas as pd
from pathlib import Path

RAW_DIR   = Path("data/raw/source_C")
OUT_FILE  = Path("data/interim/C_clean.parquet")
SAMPLE_SIZE = 200_000   # set to None to use full dataset


def normalize_text(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_list_field(val) -> str:
    """Convert stringified list or actual list to first element string."""
    if pd.isna(val):
        return ""
    if isinstance(val, list):
        return val[0] if val else ""
    try:
        parsed = ast.literal_eval(str(val))
        return parsed[0] if parsed else ""
    except Exception:
        return str(val).strip("[]'\" ")


def load_raw(raw_dir: Path) -> pd.DataFrame:
    parquet_files = list(raw_dir.glob("*.parquet"))
    json_files    = list(raw_dir.glob("*.jsonl")) + list(raw_dir.glob("*.json"))

    if parquet_files:
        df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
    elif json_files:
        df = pd.concat([pd.read_json(f, lines=True) for f in json_files], ignore_index=True)
    else:
        raise FileNotFoundError(
            f"No parquet/jsonl files found in {raw_dir}.\n"
            "Run 00_data_collection.ipynb to download Source C."
        )

    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=42).reset_index(drop=True)
        print(f"  [C] Sampled {SAMPLE_SIZE:,} rows from full dataset")
    else:
        print(f"  [C] Loaded {len(df):,} rows")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # ── 1. Rename to canonical schema ──────────────────────────────────────
    rename = {
        "parent_asin":    "asin",
        "main_category":  "category",
        "average_rating": "average_rating",
        "rating_number":  "rating_count",
        "price":          "price",
        "store":          "publisher",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # ── 2. Extract title from nested 'title' or 'details' ──────────────────
    if "title" not in df.columns and "details" in df.columns:
        df["title"] = df["details"].apply(
            lambda d: d.get("title", "") if isinstance(d, dict) else ""
        )

    # ── 3. Extract author from 'details' dict if available ─────────────────
    if "author" not in df.columns:
        if "details" in df.columns:
            df["author"] = df["details"].apply(
                lambda d: d.get("By", d.get("author", "")) if isinstance(d, dict) else ""
            )
        else:
            df["author"] = ""

    # ── 4. Category: handle list fields ────────────────────────────────────
    if "category" in df.columns:
        df["category"] = df["category"].apply(parse_list_field)
    if "categories" in df.columns and "category" not in df.columns:
        df["category"] = df["categories"].apply(parse_list_field)

    # ── 5. Normalize keys ──────────────────────────────────────────────────
    df["title_norm"]  = df.get("title",  pd.Series("")).apply(normalize_text)
    df["author_norm"] = df.get("author", pd.Series("")).apply(normalize_text)

    # ── 6. Numeric coercion ────────────────────────────────────────────────
    df["price"]          = pd.to_numeric(df.get("price"),          errors="coerce")
    df["average_rating"] = pd.to_numeric(df.get("average_rating"), errors="coerce")
    df["rating_count"]   = pd.to_numeric(df.get("rating_count"),   errors="coerce")

    df.loc[df["price"] <= 0,  "price"] = None
    df.loc[df["price"] > 500, "price"] = None

    # ── 7. Source flag ─────────────────────────────────────────────────────
    df["in_source_C"] = True

    # ── 8. Deduplicate on asin ─────────────────────────────────────────────
    before = len(df)
    df = df.sort_values("rating_count", ascending=False)
    df = df.drop_duplicates(subset=["asin"])
    print(f"  [C] Dropped {before - len(df):,} duplicates → {len(df):,} unique books")

    keep = ["asin", "title", "title_norm", "author", "author_norm",
            "category", "price", "average_rating", "rating_count",
            "publisher", "in_source_C"]
    return df[[c for c in keep if c in df.columns]]


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print("=== Preparing Source C (HuggingFace Amazon Reviews 2023) ===")
    df = load_raw(RAW_DIR)
    df = clean(df)
    df.to_parquet(OUT_FILE, index=False)
    print(f"  [C] Saved → {OUT_FILE}  ({len(df):,} rows)\n")


if __name__ == "__main__":
    main()
