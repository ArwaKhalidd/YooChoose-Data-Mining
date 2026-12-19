"""Page 5 · Visualization — Interactive Charts & Graphs with Export for ANY Dataset."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from pages._helpers import (
    detect_column_roles,
    get_available_datasets,
    load_entry_dataframe,
    set_active_workspace,
)

st.title("5. 📊 Interactive Visualization")
st.caption(
    "Build interactive charts and graphs dynamically for ANY uploaded dataset and "
    "download any chart as an interactive HTML file."
)

datasets = get_available_datasets()
if not datasets:
    st.warning("No dataset loaded yet. Upload a dataset first using the landing screen or **Switch Dataset**.")
    st.stop()

col_src, col_lim = st.columns([2.2, 1.0])
selected_label = col_src.selectbox("Active Dataset", list(datasets.keys()), key="viz_ds_select")
max_rows = col_lim.slider("Max rows to plot (0 = full file)", 0, 200_000, 50_000, step=10_000)

entry = datasets[selected_label]
set_active_workspace(entry["workspace"])

try:
    df = load_entry_dataframe(entry, nrows=None if max_rows == 0 else int(max_rows))
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

if df.empty:
    st.warning("The selected dataset is empty.")
    st.stop()

roles = detect_column_roles(df)
numeric_cols = roles["numeric"]
categorical_cols = roles["categorical"]
datetime_cols = roles["datetime"]
all_cols = list(df.columns)

chart_type = st.radio(
    "Choose Chart Type",
    ["Bar Chart", "Pie Chart", "Histogram", "Box Plot", "Scatter Plot", "Line Chart", "Correlation Heatmap"],
    horizontal=True,
)

fig = None

if chart_type == "Bar Chart":
    c1, c2, c3, c4 = st.columns(4)
    x_col = c1.selectbox("X (Category / Group)", all_cols)
    agg_mode = c2.selectbox("Metric", ["Count", "Mean", "Sum", "Median"])
    y_col = c3.selectbox("Y (Numeric)", numeric_cols) if (agg_mode != "Count" and numeric_cols) else None
    top_n = c4.slider("Top N", 5, 40, 15)

    if agg_mode == "Count":
        plot_df = df[x_col].astype(str).value_counts().head(top_n).reset_index()
        plot_df.columns = [x_col, "count"]
        fig = px.bar(plot_df, x=x_col, y="count", text_auto=True, title=f"Top {top_n} Counts of {x_col}")
    elif y_col:
        grp = df.groupby(x_col, dropna=False)[y_col]
        res = (grp.mean() if agg_mode == "Mean" else grp.sum() if agg_mode == "Sum" else grp.median()).dropna()
        plot_df = res.sort_values(ascending=False).head(top_n).reset_index(name=f"{agg_mode}_{y_col}")
        plot_df[x_col] = plot_df[x_col].astype(str)
        fig = px.bar(plot_df, x=x_col, y=f"{agg_mode}_{y_col}", text_auto=".2f", title=f"{agg_mode} of {y_col} by {x_col}")
    else:
        st.info("Select a dataset with at least one numeric column for Mean/Sum/Median.")

elif chart_type == "Pie Chart":
    c1, c2 = st.columns(2)
    cat_col = c1.selectbox("Category Column", all_cols)
    top_n = c2.slider("Top Slices", 3, 15, 8)
    vc = df[cat_col].astype(str).value_counts()
    top_df = vc.head(top_n).reset_index()
    top_df.columns = [cat_col, "count"]
    if len(vc) > top_n:
        top_df = pd.concat([top_df, pd.DataFrame([{cat_col: "Others", "count": int(vc.iloc[top_n:].sum())}])], ignore_index=True)
    fig = px.pie(top_df, names=cat_col, values="count", title=f"Distribution of {cat_col}")

elif chart_type == "Histogram":
    if not numeric_cols:
        st.info("Histogram requires at least one numeric column.")
    else:
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("Numeric Column", numeric_cols)
        bins = c2.slider("Number of Bins", 10, 100, 30)
        color_col = c3.selectbox("Color By (optional)", ["None"] + categorical_cols)
        fig = px.histogram(
            df.dropna(subset=[x_col]),
            x=x_col,
            nbins=bins,
            color=None if color_col == "None" else color_col,
            title=f"Histogram of {x_col}",
        )

elif chart_type == "Box Plot":
    if not numeric_cols:
        st.info("Box Plot requires at least one numeric column.")
    else:
        c1, c2 = st.columns(2)
        y_col = c1.selectbox("Numeric Column (Y)", numeric_cols)
        x_col = c2.selectbox("Group By (optional)", ["None"] + categorical_cols)
        fig = px.box(
            df.dropna(subset=[y_col]),
            y=y_col,
            x=None if x_col == "None" else x_col,
            title=f"Box Plot of {y_col}" + (f" by {x_col}" if x_col != "None" else ""),
        )

elif chart_type == "Scatter Plot":
    if len(numeric_cols) < 2:
        st.info("Scatter Plot requires at least 2 numeric columns.")
    else:
        c1, c2, c3 = st.columns(3)
        x_col = c1.selectbox("X Column", numeric_cols, index=0)
        y_col = c2.selectbox("Y Column", numeric_cols, index=1)
        color_col = c3.selectbox("Color By (optional)", ["None"] + categorical_cols)
        sample_df = df[[x_col, y_col] + ([color_col] if color_col != "None" else [])].dropna()
        sample_df = sample_df.sample(min(5_000, len(sample_df)), random_state=42)
        fig = px.scatter(
            sample_df,
            x=x_col,
            y=y_col,
            color=None if color_col == "None" else color_col,
            opacity=0.65,
            title=f"{y_col} vs {x_col}",
        )

elif chart_type == "Line Chart":
    if not numeric_cols:
        st.info("Line Chart requires at least one numeric column for Y.")
    else:
        x_candidates = datetime_cols + [c for c in all_cols if c not in datetime_cols]
        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X Column (Time / Ordered)", x_candidates)
        y_candidates = [c for c in numeric_cols if c != x_col]
        if not y_candidates:
            st.info("Need a different numeric column for Y.")
        else:
            y_col = c2.selectbox("Y Column (Mean)", y_candidates)
            line_df = df[[x_col, y_col]].dropna().copy()
            if x_col in datetime_cols:
                line_df[x_col] = pd.to_datetime(line_df[x_col], errors="coerce", utc=True).dt.date
            grouped = line_df.groupby(x_col)[y_col].mean().sort_index().head(100).reset_index()
            fig = px.line(grouped, x=x_col, y=y_col, markers=True, title=f"Mean {y_col} over {x_col}")

elif chart_type == "Correlation Heatmap":
    if len(numeric_cols) < 2:
        st.info("Correlation Heatmap requires at least 2 numeric columns.")
    else:
        c1, c2 = st.columns([2, 1])
        sel_cols = c1.multiselect("Select Numeric Columns", numeric_cols, default=numeric_cols[:12])
        method = c2.selectbox("Method", ["pearson", "spearman"])
        if len(sel_cols) >= 2:
            corr = df[sel_cols].corr(method=method)
            fig = px.imshow(
                corr,
                text_auto=".2f" if len(sel_cols) <= 12 else False,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title=f"{method.title()} Correlation Heatmap",
            )
        else:
            st.info("Select at least 2 numeric columns.")

if fig is not None:
    fig.update_layout(height=480)
    st.plotly_chart(fig, use_container_width=True)
    html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
    st.download_button(
        f"⬇️ Download {chart_type} (Interactive HTML)",
        data=html_bytes,
        file_name=f"{chart_type.lower().replace(' ', '_')}.html",
        mime="text/html",
    )
