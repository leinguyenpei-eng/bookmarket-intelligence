"""
prepare_B.py
============
Clean and normalize Source B: Amazon Books Reviews (Kaggle).
Kaggle dataset: mohamedbakhet/amazon-books-reviews

Expected raw files:
    data/raw/source_B/Books_rating.csv   — review rows
    data/raw/source_B/books_data.csv     — book metadata
Output: data/interim/B_clean.parquet
"""

import re
import pandas as pd
from pathlib import Path

RAW_DIR  = Path("data/raw/source_B")
OUT_FILE = Path("data/interim/B_clean.parquet")

MAX_REVIEW_CHARS = 2000   # truncate very long reviews to save memory


def normalize_text(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s).lower()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def load_raw(raw_dir: Path):
    ratings_file  = raw_dir / "Books_rating.csv"
    metadata_file = raw_dir / "books_data.csv"

    missing = [f for f in [ratings_file, metadata_file] if not f.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files: {missing}\nRun 00_data_collection.ipynb first."
        )

    ratings  = pd.read_csv(ratings_file,  on_bad_lines="skip")
    metadata = pd.read_csv(metadata_file, on_bad_lines="skip")
    print(f"  [B] Reviews:  {len(ratings):,} rows")
    print(f"  [B] Metadata: {len(metadata):,} rows")
    return ratings, metadata


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "Id":              "asin",
        "Title":           "title",
        "Price":           "price",
        "User_id":         "user_id",
        "profileName":     "reviewer_name",
        "review/helpfulness": "helpfulness",
        "review/score":    "rating",
        "review/time":     "review_timestamp",
        "review/summary":  "review_summary",
        "review/text":     "review_text",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    df["rating"]       = pd.to_numeric(df.get("rating"),  errors="coerce")
    df["price"]        = pd.to_numeric(df.get("price"),   errors="coerce")
    df["review_text"]  = df["review_text"].astype(str).str[:MAX_REVIEW_CHARS]

    # Parse helpfulness ratio  e.g. "5/8" → 0.625
    if "helpfulness" in df.columns:
        def parse_help(s):
            try:
                a, b = str(s).split("/")
                return float(a) / float(b) if float(b) > 0 else None
            except Exception:
                return None
        df["helpfulness_ratio"] = df["helpfulness"].apply(parse_help)

    return df[["asin", "title", "price", "rating", "review_text",
               "review_summary", "review_timestamp",
               "helpfulness_ratio"] if "helpfulness_ratio" in df.columns else
              ["asin", "title", "price", "rating", "review_text", "review_summary"]]


def clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "Title":        "title",
        "authors":      "author",
        "publisher":    "publisher",
        "publishedDate":"pub_date",
        "categories":   "category",
        "ratingsCount": "rating_count",
        "averageRating":"average_rating",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # categories stored as stringified list: "['Fiction', 'Drama']"
    if "category" in df.columns:
        df["category"] = (
            df["category"]
            .astype(str)
            .str.replace(r"[\[\]']", "", regex=True)
            .str.split(",").str[0]
            .str.strip()
        )

    df["average_rating"] = pd.to_numeric(df.get("average_rating"), errors="coerce")
    df["rating_count"]   = pd.to_numeric(df.get("rating_count"),   errors="coerce")

    df["title_norm"]  = df["title"].apply(normalize_text)
    df["author_norm"] = df.get("author", pd.Series("")).apply(normalize_text)

    return df[["title", "title_norm", "author", "author_norm",
               "category", "average_rating", "rating_count",
               "publisher", "pub_date"]]


def aggregate_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-book: mean rating, total review count, sample review text."""
    agg = reviews.groupby("asin").agg(
        rating_count_B  = ("rating",      "count"),
        avg_rating_B    = ("rating",      "mean"),
        sample_review   = ("review_text", lambda x: x.dropna().iloc[0] if len(x.dropna()) > 0 else ""),
        price_B         = ("price",       "median"),
    ).reset_index()
    return agg


def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print("=== Preparing Source B (Kaggle Reviews) ===")

    reviews_raw, meta_raw = load_raw(RAW_DIR)
    reviews  = clean_reviews(reviews_raw)
    metadata = clean_metadata(meta_raw)
    agg      = aggregate_reviews(reviews)

    # Merge aggregated review stats with metadata
    df = agg.merge(metadata, left_on="asin", right_on="title_norm", how="left")

    df["in_source_B"] = True

    # Final column selection
    keep = ["asin", "title", "title_norm", "author", "author_norm",
            "category", "avg_rating_B", "rating_count_B",
            "price_B", "sample_review", "publisher", "pub_date", "in_source_B"]
    df = df[[c for c in keep if c in df.columns]]

    before = len(df)
    df = df.drop_duplicates(subset=["asin"])
    print(f"  [B] Dropped {before - len(df):,} duplicates → {len(df):,} books")

    df.to_parquet(OUT_FILE, index=False)
    print(f"  [B] Saved → {OUT_FILE}  ({len(df):,} rows)\n")


if __name__ == "__main__":
    main()
