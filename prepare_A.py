"""
prepare_A.py
============
Clean and normalize Source A: Amazon Book Dataset 30k (Kaggle).
Kaggle dataset: saurabhbagchi/books-dataset

Expected raw file: data/raw/source_A/Books_Data_Clean.csv
Output:           data/interim/A_clean.parquet
"""

import re
import pandas as pd
from pathlib import Path

RAW_DIR  = Path("data/raw/source_A")
OUT_FILE = Path("data/interim/A_clean.parquet")

CATEGORY_MAP = {
    # Remap common noisy labels to canonical genre names
    "Lit & Lit Criticism":        "Literature",
    "Humor & Entertainment":      "Humor",
    "Teen & Young Adult":         "Young Adult",
    "Science & Math":             "Science",
    "Christian Books & Bibles":   "Religion & Spirituality",
    "Comics & Graphic Novels":    "Comics",
    "Gay & Lesbian":              "LGBTQ+",
    "Parenting & Relationships":  "Family & Relationships",
}


def normalize_text(s: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_raw(raw_dir: Path) -> pd.DataFrame:
    csvs = list(raw_dir.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {raw_dir}. Run 00_data_collection.ipynb first.")
    df = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in csvs], ignore_index=True)
    print(f"  [A] Loaded {len(df):,} rows from {len(csvs)} file(s)")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # ── 1. Standardize column names ────────────────────────────────────────
    col_map = {}
    for c in df.columns:
        c_norm = c.strip().lower().replace(" ", "_").replace("-", "_")
        col_map[c] = c_norm
    df = df.rename(columns=col_map)

    # Common variations across Kaggle versions
    rename = {
        "book_title": "title",
        "book_author": "author",
        "book_price": "price",
        "user_rating": "average_rating",
        "genre": "category",
        "isbn13": "isbn",
        "reviews": "rating_count",
        "number_of_reviews": "rating_count",
        "year_of_publication": "pub_year",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # ── 2. Required columns ────────────────────────────────────────────────
    for col in ["title", "author", "category"]:
        if col not in df.columns:
            df[col] = None

    # ── 3. Normalize strings ───────────────────────────────────────────────
    df["title_norm"]  = df["title"].apply(normalize_text)
    df["author_norm"] = df["author"].apply(normalize_text)

    # ── 4. Category cleanup ────────────────────────────────────────────────
    df["category"] = df["category"].str.strip().replace(CATEGORY_MAP)

    # ── 5. Numeric coercion ────────────────────────────────────────────────
    df["price"]          = pd.to_numeric(df.get("price"),          errors="coerce")
    df["average_rating"] = pd.to_numeric(df.get("average_rating"), errors="coerce")
    df["rating_count"]   = pd.to_numeric(df.get("rating_count"),   errors="coerce")
    df["pub_year"]       = pd.to_numeric(df.get("pub_year"),       errors="coerce")

    # Remove obviously wrong prices
    df.loc[df["price"] <= 0,   "price"] = None
    df.loc[df["price"] > 500,  "price"] = None
    df.loc[df["average_rating"] > 5, "average_rating"] = None

    # ── 6. ASIN placeholder (Source A may not have ASIN) ──────────────────
    if "asin" not in df.columns:
        df["asin"] = None

    # ── 7. Source flag ─────────────────────────────────────────────────────
    df["in_source_A"] = True

    # ── 8. Drop full duplicates ────────────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["title_norm", "author_norm"])
    print(f"  [A] Dropped {before - len(df):,} duplicate rows → {len(df):,} unique books")

    keep = ["asin", "title", "title_norm", "author", "author_norm",
            "category", "price", "average_rating", "rating_count",
            "pub_year", "in_source_A"]
    return df[[c for c in keep if c in df.columns]]


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print("=== Preparing Source A (Kaggle 30k) ===")
    df = load_raw(RAW_DIR)
    df = clean(df)
    df.to_parquet(OUT_FILE, index=False)
    print(f"  [A] Saved → {OUT_FILE}  ({len(df):,} rows)\n")
    print(df.dtypes)
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
