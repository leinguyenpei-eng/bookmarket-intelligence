"""
dashboard/app.py
================
Interactive Streamlit dashboard for Amazon KDP Genre Analysis.

Run: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📚 Amazon KDP Genre Analysis",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Load data ─────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent.parent / "data" / "processed"


@st.cache_data
def load_data():
    for fname in ["master_books_final.parquet",
                  "master_books_sentiment.parquet",
                  "master_books.parquet"]:
        fpath = DATA_PATH / fname
        if fpath.exists():
            df = pd.read_parquet(fpath)
            return df, fname
    st.error("No processed data found. Run notebooks 00 → 03 first.")
    st.stop()


df, loaded_from = load_data()

# ─── Sidebar filters ──────────────────────────────────────────────────────────
st.sidebar.title("🔍 Filters")

all_genres = sorted(df["category"].dropna().unique().tolist())
selected_genres = st.sidebar.multiselect(
    "Genre(s)", all_genres, default=all_genres[:10]
)

price_min, price_max = float(df["price"].min() or 0), float(df["price"].quantile(0.99) or 100)
price_range = st.sidebar.slider(
    "Price range ($)", price_min, price_max, (price_min, price_max), step=0.5
)

min_reviews = st.sidebar.number_input("Min review count", value=0, step=100)

show_bestsellers_only = st.sidebar.checkbox("Bestsellers only", value=False)

# ─── Apply filters ─────────────────────────────────────────────────────────────
mask = pd.Series([True] * len(df), index=df.index)
if selected_genres:
    mask &= df["category"].isin(selected_genres)
mask &= df["price"].between(price_range[0], price_range[1]) | df["price"].isna()
if min_reviews > 0:
    mask &= df["rating_count"].fillna(0) >= min_reviews
if show_bestsellers_only and "is_bestseller" in df.columns:
    mask &= df["is_bestseller"].fillna(False)

dff = df[mask].copy()

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("📚 Amazon KDP Genre Analysis Dashboard")
st.caption(f"Data loaded from: `{loaded_from}` · Showing **{len(dff):,}** of **{len(df):,}** books")

# ─── KPI row ──────────────────────────────────────────────────────────────────
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
kpi1.metric("Books", f"{len(dff):,}")
kpi2.metric("Genres", f"{dff['category'].nunique()}")
kpi3.metric("Median Price", f"${dff['price'].median():.2f}" if dff['price'].notna().any() else "N/A")
kpi4.metric("Avg Rating", f"{dff['average_rating'].mean():.2f}" if dff['average_rating'].notna().any() else "N/A")
kpi5.metric("Bestsellers", f"{dff.get('is_bestseller', pd.Series(False)).sum():,}")

st.divider()

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Genre Overview", "💲 Price Analysis",
                                   "⭐ Ratings & Reviews", "🤖 Clusters"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Genre Overview
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Genre Distribution")

    col1, col2 = st.columns(2)

    with col1:
        genre_counts = dff["category"].value_counts().nlargest(20)
        fig = px.bar(genre_counts, orientation="h",
                     title="Top 20 Genres by Book Count",
                     labels={"value": "Count", "index": "Genre"},
                     color=genre_counts.values,
                     color_continuous_scale="Blues")
        fig.update_layout(height=500, yaxis={"categoryorder": "total ascending"},
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.pie(values=genre_counts.nlargest(10).values,
                      names=genre_counts.nlargest(10).index,
                      title="Top 10 Genres — Share of Books")
        fig2.update_layout(height=500)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Genre Stats Table")
    genre_stats = (
        dff[dff["category"].notna()]
        .groupby("category")
        .agg(
            book_count     = ("title",          "count"),
            median_price   = ("price",          "median"),
            avg_rating     = ("average_rating", "mean"),
            total_reviews  = ("rating_count",   "sum"),
        )
        .round(2)
        .sort_values("total_reviews", ascending=False)
    )
    st.dataframe(genre_stats, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Price Analysis
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Price Analysis")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(dff[dff["price"].between(0.5, 80)],
                           x="price", nbins=60,
                           title="Price Distribution",
                           color_discrete_sequence=["#636EFA"])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top_price = (
            dff[dff["category"].notna()]
            .groupby("category")["price"]
            .median()
            .nlargest(15)
            .reset_index()
        )
        fig2 = px.bar(top_price, x="price", y="category", orientation="h",
                      title="Top 15 Genres by Median Price",
                      color="price", color_continuous_scale="Oranges",
                      labels={"price": "Median Price ($)", "category": "Genre"})
        fig2.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
        st.plotly_chart(fig2, use_container_width=True)

    # Box plot
    top15_genres = dff["category"].value_counts().nlargest(15).index
    df_box = dff[dff["category"].isin(top15_genres) & dff["price"].between(0.5, 60)]
    fig3 = px.box(df_box, x="category", y="price",
                  title="Price Distribution per Genre (box plot)",
                  color="category")
    fig3.update_xaxes(tickangle=45, categoryorder="median descending")
    fig3.update_layout(showlegend=False, height=450)
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Ratings & Reviews
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Ratings & Reviews")

    col1, col2 = st.columns(2)

    with col1:
        # Volume vs price scatter
        df_scat = dff[
            dff["price"].between(0.5, 80) &
            dff["rating_count"].notna() &
            dff["category"].notna()
        ].sample(min(4000, len(dff)), random_state=42)

        fig = px.scatter(df_scat, x="rating_count", y="price",
                         color="category",
                         log_x=True,
                         hover_data=["title"],
                         opacity=0.45,
                         title="Price vs Review Count (log scale)",
                         labels={"rating_count": "Review Count (log)",
                                 "price": "Price ($)"})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        avg_rating_genre = (
            dff[dff["category"].notna() & dff["average_rating"].notna()]
            .groupby("category")["average_rating"]
            .mean()
            .nlargest(15)
            .reset_index()
        )
        fig2 = px.bar(avg_rating_genre, x="average_rating", y="category",
                      orientation="h",
                      title="Top 15 Genres by Average Rating",
                      color="average_rating",
                      color_continuous_scale="Greens",
                      labels={"average_rating": "Avg Rating", "category": "Genre"})
        fig2.update_layout(yaxis={"categoryorder": "total ascending"},
                           height=450, xaxis_range=[3.5, 5])
        st.plotly_chart(fig2, use_container_width=True)

    # Sentiment if available
    if "sentiment_score" in dff.columns and dff["sentiment_score"].notna().any():
        st.subheader("Sentiment Analysis")
        sent_genre = (
            dff[dff["category"].notna()]
            .groupby("category")["sentiment_score"]
            .mean()
            .sort_values(ascending=True)
            .reset_index()
        )
        fig3 = px.bar(sent_genre.tail(20), x="sentiment_score", y="category",
                      orientation="h",
                      title="Average Review Sentiment by Genre (VADER)",
                      color="sentiment_score", color_continuous_scale="RdYlGn",
                      labels={"sentiment_score": "Avg Sentiment", "category": "Genre"})
        fig3.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
        st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Clusters
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Book Clusters")

    if "cluster_label" in dff.columns and dff["cluster_label"].notna().any():
        cluster_features = ["price", "average_rating", "log_rating_count"]
        cluster_features = [c for c in cluster_features if c in dff.columns]

        df_cl = dff[cluster_features + ["cluster_label", "category", "title"]].dropna()

        # Parallel coordinates
        fig = px.parallel_coordinates(
            df_cl,
            dimensions=cluster_features,
            color=df_cl["cluster_label"].astype("category").cat.codes,
            color_continuous_scale="Viridis",
            title="Cluster Profiles — Parallel Coordinates"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Cluster counts
        col1, col2 = st.columns(2)
        with col1:
            cluster_n = dff["cluster_label"].value_counts()
            fig2 = px.pie(values=cluster_n.values, names=cluster_n.index,
                          title="Books per Cluster")
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            cluster_stats = (
                df_cl.groupby("cluster_label")[cluster_features]
                .mean().round(2)
            )
            st.dataframe(cluster_stats, use_container_width=True)
    else:
        st.info("Cluster data not available. Run notebook 03_modeling.ipynb first.")

st.divider()
st.caption("Capstone Project · Amazon KDP Genre & Price Analysis · Data Science Portfolio")
