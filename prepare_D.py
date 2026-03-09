"""
prepare_D.py
============
Clean and normalize Source D: Amazon Popular Books (GitHub / Luminati).
GitHub: luminati-io/Amazon-popular-books-dataset

Expected raw file: data/raw/source_D/Amazon_popular_books.csv
Output:            data/interim/D_clean.parquet
"""

import re
import pandas as pd
from pathlib import Path

RAW_DIR  = Path("data/raw/source_D")
OUT_FILE = Path("data/interim/D_clean.parquet")


def normalize_text(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_raw(raw_dir: Path) -> pd.DataFrame:
    csvs = list(raw_dir.glob("*.csv"))
    jsons = list(raw_dir.glob("*.json"))

    if csvs:
        df = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in csvs], ignore_index=True)
    elif jsons:
        df = pd.concat([pd.read_json(f) for f in jsons], ignore_index=True)
    else:
        raise FileNotFoundError(
            f"No CSV/JSON found in {raw_dir}.\nRun 00_data_collection.ipynb first."
        )

    print(f"  [D] Loaded {len(df):,} rows from {raw_dir}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # ── 1. Normalize column names ───────────────────────────────────────────
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]

    rename = {
        "book_title":       "title",
        "name":             "title",
        "book_name":        "title",
        "book_author":      "author",
        "authors":          "author",
        "book_price":       "price",
        "book_rating":      "average_rating",
        "star_rating":      "average_rating",
        "customer_reviews": "rating_count",
        "reviews":          "rating_count",
        "genre":            "category",
        "book_genre":       "category",
        "bestseller_rank":  "rank",
        "rank":             "rank",
        "asin":             "asin",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # ── 2. Normalize text keys ──────────────────────────────────────────────
    df["title_norm"]  = df.get("title",  pd.Series("")).apply(normalize_text)
    df["author_norm"] = df.get("author", pd.Series("")).apply(normalize_text)

    # ── 3. Parse price — may have "$" or "£" prefix ─────────────────────────
    if "price" in df.columns:
        df["price"] = (
            df["price"]
            .astype(str)
            .str.replace(r"[^\d.]", "", regex=True)
        )
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df.loc[df["price"] <= 0,  "price"] = None
        df.loc[df["price"] > 500, "price"] = None

    # ── 4. Parse rating_count — may have commas e.g. "12,345" ───────────────
    if "rating_count" in df.columns:
        df["rating_count"] = (
            df["rating_count"]
            .astype(str)
            .str.replace(r"[^\d]", "", regex=True)
        )
        df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce")

    # ── 5. Average rating ───────────────────────────────────────────────────
    df["average_rating"] = pd.to_numeric(df.get("average_rating"), errors="coerce")
    df.loc[df["average_rating"] > 5, "average_rating"] = None

    # ── 6. Rank (lower = more popular) ─────────────────────────────────────
    df["rank"] = pd.to_numeric(df.get("rank"), errors="coerce")

    # ── 7. Source flags ─────────────────────────────────────────────────────
    df["in_source_D"]  = True
    df["is_bestseller"] = True   # All records in this source are bestsellers

    # ── 8. ASIN ─────────────────────────────────────────────────────────────
    if "asin" not in df.columns:
        df["asin"] = None

    # ── 9. Deduplicate ───────────────────────────────────────────────────────
    before = len(df)
    dedup_cols = ["asin"] if df["asin"].notna().any() else ["title_norm"]
    df = df.drop_duplicates(subset=dedup_cols)
    print(f"  [D] Dropped {before - len(df):,} duplicates → {len(df):,} bestseller books")

    keep = ["asin", "title", "title_norm", "author", "author_norm",
            "category", "price", "average_rating", "rating_count",
            "rank", "is_bestseller", "in_source_D"]
    return df[[c for c in keep if c in df.columns]]


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print("=== Preparing Source D (GitHub Popular Books) ===")
    df = load_raw(RAW_DIR)
    df = clean(df)
    df.to_parquet(OUT_FILE, index=False)
    print(f"  [D] Saved → {OUT_FILE}  ({len(df):,} rows)\n")


if __name__ == "__main__":
    main()
