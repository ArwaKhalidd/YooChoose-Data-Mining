"""Page: Universal Dynamic EDA & Interactive Visualizations (Person 2 + Person 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from pages._helpers import (
    detect_column_roles,
    get_available_datasets,
    load_entry_dataframe,
    load_sessionrec_module,
    set_active_workspace,
)

st.title("📈 Dynamic EDA & Interactive Visualizations")
st.caption(
    "Works on ANY uploaded or built-in dataset: explore univariate, bivariate, correlation, "
    "groupby, temporal trends, and session transition patterns dynamically."
)

eda = load_sessionrec_module("eda")
viz = load_sessionrec_module("visualizations")

datasets = get_available_datasets()
if not datasets:
    st.warning("No datasets found. Load or upload a dataset in **Data Explorer** first.")
    st.stop()

col_src, col_rows = st.columns([2, 1])
selected_label = col_src.selectbox("Select Dataset", list(datasets.keys()))
max_rows = col_rows.slider(
    "Max rows to analyze (0 = full file)",
    min_value=0,
    max_value=500_000,
    value=150_000,
    step=25_000,
)

entry = datasets[selected_label]
set_active_workspace(entry["workspace"])

try:
    df_raw = load_entry_dataframe(entry, nrows=None if max_rows == 0 else int(max_rows))
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

if df_raw.empty:
    st.error("Dataset is empty.")
    st.stop()

roles = detect_column_roles(df_raw)
numeric_cols = roles["numeric"]
categorical_cols = roles["categorical"]
datetime_cols = roles["datetime"]

# Parse any detected datetime columns
df_work = df_raw.copy()
for dcol in datetime_cols:
    if not pd.api.types.is_datetime64_any_dtype(df_work[dcol]):
        df_work[dcol] = pd.to_datetime(df_work[dcol], errors="coerce", utc=True)

# ------------------------------------------------------------------
# Dynamic Interactive Filters
# ------------------------------------------------------------------
with st.expander("Interactive Data Filters", expanded=False):
    df = df_work.copy()
    if datetime_cols:
        dt_filter_col = st.selectbox("Filter by datetime column", ["None"] + datetime_cols)
        if dt_filter_col != "None":
            valid_dt = df[dt_filter_col].dropna()
            if not valid_dt.empty:
                d_min, d_max = valid_dt.min().date(), valid_dt.max().date()
                dr = st.date_input("Date range", value=(d_min, d_max), min_value=d_min, max_value=d_max)
                if isinstance(dr, (tuple, list)) and len(dr) == 2:
                    df = df[
                        (df[dt_filter_col] >= pd.Timestamp(dr[0], tz="UTC"))
                        & (df[dt_filter_col] <= pd.Timestamp(dr[1], tz="UTC") + pd.Timedelta(days=1))
                    ]

    if categorical_cols:
        cat_filter_col = st.selectbox("Filter by categorical column", ["None"] + categorical_cols)
        if cat_filter_col != "None":
            top_vals = df[cat_filter_col].dropna().astype(str).value_counts().head(50).index.tolist()
            picked_vals = st.multiselect("Keep values", options=top_vals)
            if picked_vals:
                df = df[df[cat_filter_col].astype(str).isin(picked_vals)]

    if numeric_cols:
        num_filter_col = st.selectbox("Filter by numeric range", ["None"] + numeric_cols)
        if num_filter_col != "None":
            s_num = df[num_filter_col].dropna()
            if not s_num.empty and float(s_num.min()) < float(s_num.max()):
                lo, hi = st.slider(
                    f"Range for {num_filter_col}",
                    min_value=float(s_num.min()),
                    max_value=float(s_num.max()),
                    value=(float(s_num.min()), float(s_num.max())),
                )
                df = df[(df[num_filter_col] >= lo) & (df[num_filter_col] <= hi)]

if df.empty:
    st.warning("No rows match the current filter criteria.")
    st.stop()

# KPI Strip
total_cells = max(1, df.shape[0] * df.shape[1])
missing_pct = df.isna().sum().sum() / total_cells * 100
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Filtered Rows", f"{len(df):,}")
k2.metric("Columns", f"{df.shape[1]:,}")
k3.metric("Numeric Cols", f"{len(numeric_cols)}")
k4.metric("Categorical Cols", f"{len(categorical_cols)}")
k5.metric("Missing %", f"{missing_pct:.2f}%")

tab_uni, tab_biv, tab_time, tab_sess = st.tabs([
    "1. Univariate Analysis",
    "2. Bivariate, GroupBy & Correlation",
    "3. Temporal & Activity",
    "4. Session & Sequence Analysis",
])

# ------------------------------------------------------------------
# Tab 1: Generic Univariate Analysis
# ------------------------------------------------------------------
with tab_uni:
    if numeric_cols:
        st.subheader("Numeric Summary Statistics")
        num_summary = eda.describe_numeric_table(df[numeric_cols])
        st.dataframe(num_summary.round(3), use_container_width=True)

        sel_num = st.selectbox("Inspect numeric column", numeric_cols)
        bins = st.slider("Histogram bins", 10, 80, 30)
        u1, u2 = st.columns(2)
        with u1:
            st.plotly_chart(viz.histogram(df.dropna(subset=[sel_num]), sel_num, bins=bins), use_container_width=True)
        with u2:
            st.plotly_chart(viz.box_plot(df.dropna(subset=[sel_num]), sel_num), use_container_width=True)
    else:
        st.info("No numeric columns detected in this dataset.")

    if categorical_cols:
        st.subheader("Categorical Frequency Distribution")
        sel_cat = st.selectbox("Inspect categorical column", categorical_cols)
        top_n_cat = st.slider("Top N categories", 5, 30, 15)
        freq_df = eda.frequency_distribution(df.assign(**{sel_cat: df[sel_cat].astype(str)}), sel_cat, top_n=top_n_cat)

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            st.plotly_chart(viz.bar_chart(freq_df, sel_cat, "count", f"Top {top_n_cat} values in {sel_cat}"), use_container_width=True)
        with c2:
            top8 = freq_df.head(8)[[sel_cat, "count"]]
            others_cnt = max(0, len(df) - int(top8["count"].sum()))
            pie_df = pd.concat([top8, pd.DataFrame([{sel_cat: "Others", "count": others_cnt}])], ignore_index=True)
            st.plotly_chart(viz.pie_chart(pie_df, sel_cat, "count", f"Share of Top 8 in {sel_cat}"), use_container_width=True)

        st.download_button(
            f"Download {sel_cat} frequency CSV",
            freq_df.to_csv(index=False).encode("utf-8"),
            file_name=f"eda_{sel_cat}_freq.csv",
            mime="text/csv",
        )

# ------------------------------------------------------------------
# Tab 2: Bivariate, GroupBy & Correlation
# ------------------------------------------------------------------
with tab_biv:
    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Bivariate Scatter & Correlation")
        if len(numeric_cols) >= 2:
            x_col = st.selectbox("X column", numeric_cols, index=0)
            y_col = st.selectbox("Y column", numeric_cols, index=min(1, len(numeric_cols) - 1))
            color_col = st.selectbox("Color by (optional)", ["None"] + categorical_cols)

            pair_df = df[[x_col, y_col] + ([color_col] if color_col != "None" else [])].dropna()
            if not pair_df.empty:
                biv = eda.bivariate_analysis(pair_df, x_col, y_col)
                b1, b2 = st.columns(2)
                b1.metric("Pearson r", f"{biv['pearson']:.4f}" if pd.notna(biv["pearson"]) else "N/A")
                b2.metric("Spearman rho", f"{biv['spearman']:.4f}" if pd.notna(biv["spearman"]) else "N/A")
                sample_p = pair_df.sample(min(5000, len(pair_df)), random_state=42)
                st.plotly_chart(
                    viz.scatter_plot(sample_p, x_col, y_col, color=None if color_col == "None" else color_col),
                    use_container_width=True,
                )
        else:
            st.info("Need at least 2 numeric columns for scatter & bivariate correlation.")

    with c_right:
        st.subheader("Correlation Matrix")
        if len(numeric_cols) >= 2:
            corr_method = st.selectbox("Correlation method", ["pearson", "spearman"])
            corr = eda.correlation_matrix(df[numeric_cols], method=corr_method)
            st.plotly_chart(viz.correlation_heatmap(corr), use_container_width=True)
            st.dataframe(corr.round(3), use_container_width=True)
        else:
            st.info("Need at least 2 numeric columns for a correlation matrix.")

    st.divider()
    st.subheader("Dynamic GroupBy Aggregation")
    group_candidates = categorical_cols + [c for c in numeric_cols if df[c].nunique() <= 50]
    if group_candidates:
        g1, g2, g3 = st.columns(3)
        grp_col = g1.selectbox("Group By", group_candidates)
        val_col = g2.selectbox("Target Column", numeric_cols if numeric_cols else list(df.columns))
        agg_choices = ["count", "nunique"] if val_col not in numeric_cols else ["mean", "sum", "median", "count", "min", "max"]
        agg_fn = g3.selectbox("Aggregation", agg_choices)

        agg_df = df.groupby(grp_col, dropna=False)[val_col].agg(agg_fn).reset_index(name=f"{val_col}_{agg_fn}")
        agg_df = agg_df.sort_values(f"{val_col}_{agg_fn}", ascending=False).head(25)
        st.plotly_chart(
            viz.bar_chart(agg_df, grp_col, f"{val_col}_{agg_fn}", f"{agg_fn.title()} of {val_col} by {grp_col}"),
            use_container_width=True,
        )
        st.dataframe(agg_df, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------
# Tab 3: Temporal & Activity Heatmaps
# ------------------------------------------------------------------
with tab_time:
    if datetime_cols:
        tcol = st.selectbox("Datetime column", datetime_cols)
        tdf = df.dropna(subset=[tcol]).copy()
        if not tdf.empty:
            tdf["date"] = tdf[tcol].dt.date
            tdf["hour"] = tdf[tcol].dt.hour
            tdf["weekday"] = tdf[tcol].dt.day_name()

            daily = tdf.groupby("date").size().reset_index(name="events")
            hourly = tdf.groupby("hour").size().reset_index(name="events")

            tm1, tm2 = st.columns(2)
            with tm1:
                st.plotly_chart(viz.line_chart(daily, "date", "events", f"Records over Time ({tcol})"), use_container_width=True)
            with tm2:
                st.plotly_chart(viz.line_chart(hourly, "hour", "events", f"Activity by Hour ({tcol})"), use_container_width=True)

            days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            pt = tdf.pivot_table(index="weekday", columns="hour", aggfunc="size", fill_value=0).reindex(days).fillna(0)
            st.plotly_chart(viz.activity_heatmap(pt), use_container_width=True)
    else:
        st.info("No datetime columns detected in this dataset.")

# ------------------------------------------------------------------
# Tab 4: Dynamic Session & Sequence Analysis (User-Mapped Columns)
# ------------------------------------------------------------------
with tab_sess:
    st.subheader("Dynamic Session & Sequential Transition Analysis")
    st.caption("Map ANY columns from your dataset to Session ID, Item ID, and Timestamp (or row order).")

    all_cols = list(df.columns)
    s_default = all_cols.index(roles["session_guess"]) if roles["session_guess"] in all_cols else 0
    i_default = all_cols.index(roles["item_guess"]) if roles["item_guess"] in all_cols else min(1, len(all_cols) - 1)
    time_options = ["(Use row order)"] + all_cols
    t_default = time_options.index(roles["time_guess"]) if roles["time_guess"] in time_options else 0

    m1, m2, m3 = st.columns(3)
    sess_col = m1.selectbox("Session / User / Order ID Column", all_cols, index=s_default, key="eda_sess_col")
    item_col = m2.selectbox("Item / Product Column", all_cols, index=i_default, key="eda_item_col")
    time_choice = m3.selectbox("Timestamp Column", time_options, index=t_default, key="eda_time_col")

    if sess_col == item_col:
        st.warning("Session column and Item column must be different.")
    else:
        mapped = pd.DataFrame({
            "session_id": df[sess_col],
            "item_id": df[item_col],
        })
        if time_choice == "(Use row order)":
            mapped["timestamp"] = pd.Timestamp("2020-01-01T00:00:00Z") + pd.to_timedelta(np.arange(len(mapped)), unit="s")
        else:
            mapped["timestamp"] = df[time_choice]

        mapped = eda.prepare(mapped)
        if mapped.empty:
            st.warning("Mapped session DataFrame is empty after cleaning missing values / invalid timestamps.")
        else:
            sess_tbl = eda.session_table(mapped)
            sk1, sk2, sk3, sk4 = st.columns(4)
            sk1.metric("Sessions", f"{mapped['session_id'].nunique():,}")
            sk2.metric("Unique Items", f"{mapped['item_id'].nunique():,}")
            sk3.metric("Single-Item Sessions", f"{(sess_tbl['n_events'] == 1).mean() * 100:.1f}%")
            sk4.metric("Self-Transitions (A→A)", f"{eda.self_transition_share(mapped):.1f}%")

            c1, c2 = st.columns(2)
            with c1:
                dist = eda.session_length_distribution(sess_tbl)
                st.plotly_chart(viz.session_length_chart(dist, max_len=30), use_container_width=True)
            with c2:
                top_it = eda.top_items(mapped, 15)
                st.plotly_chart(viz.bar_chart(top_it, "item_id", "views", f"Top 15 {item_col}"), use_container_width=True)

            ex_self = st.checkbox("Exclude self-transitions (A -> A)", value=True, key="eda_ex_self")
            trans = eda.next_item_transitions(mapped, top_n=20, exclude_self=ex_self)
            seqs = eda.most_common_sequences(mapped, length=3, top_n=15, exclude_repeats=ex_self)

            tr1, tr2 = st.columns(2)
            with tr1:
                if not trans.empty:
                    st.plotly_chart(viz.transitions_chart(trans, top_n=15), use_container_width=True)
            with tr2:
                if not seqs.empty:
                    st.plotly_chart(viz.bar_chart(seqs, "sequence", "count", "Most Common 3-Item Sequences", horizontal=True), use_container_width=True)
