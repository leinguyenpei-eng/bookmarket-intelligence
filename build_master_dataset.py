"""
build_master_dataset.py
=======================
Combine Sources A, B, C, D into a single master_books.parquet.

Join strategy (priority order):
  1. asin       — exact match if both sides have non-null ASIN
  2. title_norm + author_norm  — exact text match after normalization
  3. title_norm only           — last resort, more false positives

Conflict resolution rules:
  price:          prefer A → C → D → B
  average_rating: prefer C → B → A → D  (C is most recent)
  rating_count:   take max across all sources
  category:       prefer A → C → D → B
"""

import re
import pandas as pd
from pathlib import Path

INTERIM_DIR = Path("data/interim")
OUT_FILE    = Path("data/processed/master_books.parquet")
SOURCES     = ["A", "B", "C", "D"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def coalesce(*series):
    """Return first non-null value across multiple Series (left to right)."""
    result = series[0].copy()
    for s in series[1:]:
        result = result.combine_first(s)
    return result


def safe_max(*series):
    """Element-wise max across Series, ignoring NaN."""
    df = pd.concat(series, axis=1)
    return df.max(axis=1)


# ─── Load ─────────────────────────────────────────────────────────────────────

def load_sources() -> dict:
    dfs = {}
    for src in SOURCES:
        path = INTERIM_DIR / f"{src}_clean.parquet"
        if not path.exists():
            print(f"  ⚠  {path} not found — skipping Source {src}")
            continue
        dfs[src] = pd.read_parquet(path)
        print(f"  Loaded {src}: {len(dfs[src]):,} rows")
    return dfs


# ─── Merge ────────────────────────────────────────────────────────────────────

def merge_sources(dfs: dict) -> pd.DataFrame:
    """
    Strategy:
      - Start with Source A as the backbone (most complete metadata).
      - Incrementally LEFT JOIN B, C, D.
      - Each join adds new columns with suffix _X.
      - After all joins, apply conflict resolution.
    """
    if "A" not in dfs:
        # Fall back to largest available source as core
        core_key = max(dfs, key=lambda k: len(dfs[k]))
        print(f"  Source A missing — using Source {core_key} as core")
    else:
        core_key = "A"

    master = dfs[core_key].copy()
    master["core_source"] = core_key

    for src, df in dfs.items():
        if src == core_key:
            continue
        print(f"  Merging Source {src} into master …")

        df_merge = df.copy()

        # ── Try join on asin first ─────────────────────────────────────────
        has_asin_master = master["asin"].notna()
        has_asin_src    = df_merge["asin"].notna()

        if has_asin_master.any() and has_asin_src.any():
            merged_asin = master[has_asin_master].merge(
                df_merge[has_asin_src],
                on="asin", how="left", suffixes=("", f"_{src}")
            )
            unmatched = master[~has_asin_master]
            master = pd.concat([merged_asin, unmatched], ignore_index=True)
            print(f"    ASIN join: {has_asin_master.sum():,} books attempted")

        # ── Fallback: title_norm + author_norm ────────────────────────────
        needs_merge = master[[f"in_source_{src}" if f"in_source_{src}" in master.columns
                               else "asin"]].isna().all(axis=1)
        if needs_merge.any():
            df_fb = df_merge.rename(columns={
                c: f"{c}_{src}" for c in df_merge.columns
                if c not in ["title_norm", "author_norm"]
            })
            master = master.merge(
                df_fb,
                on=["title_norm", "author_norm"],
                how="left",
                suffixes=("", f"_{src}_fb")
            )
            print(f"    title+author fallback for {needs_merge.sum():,} rows")

        # ── Ensure source flag column exists ──────────────────────────────
        flag_col = f"in_source_{src}"
        if flag_col not in master.columns:
            master[flag_col] = False
        master[flag_col] = master[flag_col].fillna(False)

    return master


# ─── Conflict resolution ──────────────────────────────────────────────────────

def resolve_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    print("  Resolving column conflicts …")

    def get_col(base, suffix=""):
        col = f"{base}{suffix}" if suffix else base
        if col in df.columns:
            return df[col]
        return pd.Series([None] * len(df), index=df.index)

    # price: prefer A → C → D → B
    df["price"] = coalesce(
        get_col("price"),
        get_col("price", "_C"),
        get_col("price", "_D"),
        get_col("price_B"),
    )

    # average_rating: prefer C → B → A → D
    df["average_rating"] = coalesce(
        get_col("average_rating", "_C"),
        get_col("avg_rating_B"),
        get_col("average_rating"),
        get_col("average_rating", "_D"),
    )

    # rating_count: max across all sources
    rc_cols = [c for c in df.columns if "rating_count" in c]
    if rc_cols:
        df["rating_count"] = safe_max(*[df[c] for c in rc_cols])

    # category: prefer A → C → D → B
    df["category"] = coalesce(
        get_col("category"),
        get_col("category", "_C"),
        get_col("category", "_D"),
    )

    # review_text: from B
    review_col = next((c for c in ["sample_review", "review_text"] if c in df.columns), None)
    if review_col:
        df["review_text"] = df[review_col]

    # is_bestseller
    df["is_bestseller"] = df.get("is_bestseller", pd.Series(False, index=df.index)).fillna(False)

    # rank (from D)
    if "rank" not in df.columns:
        df["rank"] = None

    return df


# ─── Final cleanup ────────────────────────────────────────────────────────────

def finalize(df: pd.DataFrame) -> pd.DataFrame:
    print("  Finalizing master dataset …")

    # Source list column
    df["source_list"] = df.apply(
        lambda r: ",".join([s for s in SOURCES if r.get(f"in_source_{s}", False)]),
        axis=1
    )
    df["source_count"] = df["source_list"].str.count(",") + 1
    df.loc[df["source_list"] == "", "source_count"] = 0

    # Derived features useful for EDA/modeling
    df["log_rating_count"] = df["rating_count"].apply(
        lambda x: __import__("math").log1p(x) if pd.notna(x) and x > 0 else None
    )
    df["price_bucket"] = pd.cut(
        df["price"],
        bins=[0, 3, 6, 10, 15, 25, 50, 500],
        labels=["<$3", "$3-6", "$6-10", "$10-15", "$15-25", "$25-50", ">$50"],
        right=False
    )

    # Drop messy duplicate suffix columns — keep only canonical names
    keep = [
        "asin", "title", "title_norm", "author", "author_norm",
        "category", "price", "price_bucket", "average_rating", "rating_count",
        "log_rating_count", "is_bestseller", "rank",
        "review_text", "pub_year", "publisher",
        "in_source_A", "in_source_B", "in_source_C", "in_source_D",
        "source_list", "source_count", "core_source",
    ]
    df = df[[c for c in keep if c in df.columns]]

    # Final dedup
    before = len(df)
    df = df.drop_duplicates(subset=["title_norm", "author_norm"])
    print(f"  Final dedup: {before:,} → {len(df):,} unique books")

    # Coverage stats
    print("\n  === Coverage Report ===")
    for col in ["price", "average_rating", "rating_count", "review_text", "category"]:
        if col in df.columns:
            pct = df[col].notna().mean() * 100
            print(f"    {col:<20}: {pct:5.1f}% non-null")

    print("\n  Books per source combination:")
    print(df["source_list"].value_counts().head(10).to_string())

    return df


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print("=== Building Master Dataset ===\n")

    dfs    = load_sources()
    if not dfs:
        raise RuntimeError("No interim files found. Run prepare_*.py scripts first.")

    master = merge_sources(dfs)
    master = resolve_conflicts(master)
    master = finalize(master)

    master.to_parquet(OUT_FILE, index=False)
    print(f"\n✅ Master dataset saved → {OUT_FILE}  ({len(master):,} books)")

    # Also save CSV for quick inspection
    csv_path = OUT_FILE.with_suffix(".csv")
    master.to_csv(csv_path, index=False)
    print(f"✅ CSV copy saved → {csv_path}")


if __name__ == "__main__":
    main()
