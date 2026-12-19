"""Page 2 - Dataset Explorer: load ANY dataset (upload / previous upload / built-in sample) and inspect it."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from pages._helpers import (
    SUPPORTED_EXTENSIONS,
    WORKSPACES_ROOT,
    detect_column_roles,
    set_active_workspace,
    slugify,
)
from src.data_loader import (
    get_column_info,
    get_descriptive_stats,
    get_head_tail,
    get_overview,
    load_dataset,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_FOLDER = PROJECT_DIR / "data" / "sample"
UPLOAD_FOLDER = PROJECT_DIR / "data" / "raw" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# Built-in samples are optional: only the ones that exist on disk are offered.
BUILTIN_SAMPLES = {
    "Sample: Clicks": ("clicks", "clicks-sample.dat"),
    "Sample: Buys": ("buys", "buys-sample.dat"),
    "Sample: Test": ("test", "test-sample.dat"),
}

st.title("🔍 Data Explorer")
st.caption(
    "Load any dataset (CSV, TSV, TXT, DAT, Excel), preview its structure and statistics. "
    "Data Quality & Cleaning later processes the complete registered source file."
)

# ------------------------------------------------------------------
# 1. Choose source
# ------------------------------------------------------------------
st.subheader("1. Choose a dataset")

source_options = ["Upload a new file", "Use a previously uploaded file"]
available_samples = {k: v for k, v in BUILTIN_SAMPLES.items() if (SAMPLE_FOLDER / v[1]).is_file()}
if available_samples:
    source_options.append("Use a built-in sample")

previous_uploads = sorted(
    [p for p in UPLOAD_FOLDER.iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS],
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)

c_src, c_rows = st.columns([1.6, 1.0])
source_mode = c_src.selectbox("Data source", source_options)
nrows = c_rows.slider("Maximum preview rows", min_value=1_000, max_value=100_000, value=10_000, step=1_000)

dataset_type: str = "generic"
source_path: Path | None = None
uploaded_file = None

if source_mode == "Upload a new file":
    uploaded_file = st.file_uploader("Upload your dataset", type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)])
elif source_mode == "Use a previously uploaded file":
    if previous_uploads:
        chosen_name = st.selectbox("Previously uploaded files", [p.name for p in previous_uploads])
        source_path = UPLOAD_FOLDER / chosen_name
    else:
        st.info("No previous uploads yet. Use **Upload a new file**.")
else:
    sample_label = st.selectbox("Built-in sample", list(available_samples))
    dataset_type, sample_file = available_samples[sample_label]
    source_path = SAMPLE_FOLDER / sample_file

if st.button("Load Dataset", type="primary"):
    try:
        if source_mode == "Upload a new file":
            if uploaded_file is None:
                st.warning("Please upload a dataset first.")
                st.stop()
            file_bytes = uploaded_file.getvalue()
            safe_name = Path(uploaded_file.name).name
            digest = hashlib.sha256(file_bytes).hexdigest()[:12]
            source_path = UPLOAD_FOLDER / f"{Path(safe_name).stem}-{digest}{Path(safe_name).suffix}"
            source_path.write_bytes(file_bytes)
        elif source_path is None or not source_path.is_file():
            st.warning("Please choose a dataset file first.")
            st.stop()

        df_loaded = load_dataset(
            source_path,
            nrows=int(nrows),
            dataset_type=None if dataset_type == "generic" else dataset_type,
        )
        if df_loaded.empty:
            st.error("The selected dataset is empty.")
            st.stop()

        st.session_state.update(
            data=df_loaded.copy(deep=True),
            dataset_type=dataset_type,
            data_is_preview=True,
            dataset_source_path=str(source_path.resolve()),
            dataset_source_name=source_path.name,
            dataset_source_is_full=True,
        )
        if dataset_type == "generic":
            set_active_workspace(WORKSPACES_ROOT / slugify(source_path.name))
        for key in ("dynamic_profile", "dynamic_clean_result", "dynamic_after_profile", "_dynamic_source_key"):
            st.session_state.pop(key, None)

        st.success(
            f"Preview loaded: {len(df_loaded):,} rows × {len(df_loaded.columns)} columns. "
            f"Full source registered: {source_path.name}"
        )
    except Exception as error:
        st.error(f"Could not load the dataset: {error}")

df = st.session_state.get("data")
source_value = st.session_state.get("dataset_source_path")

if df is None:
    st.info("Select a dataset and click **Load Dataset** to start exploring.")
    st.stop()

if source_value:
    st.info(
        "Tables and statistics below describe the **preview only**. "
        "The Data Quality & Cleaning page scans the complete registered source."
    )
    st.caption(f"Full source: `{source_value}`")

# ------------------------------------------------------------------
# 2. Explore
# ------------------------------------------------------------------
st.subheader("2. Explore")
overview = get_overview(df)
roles = detect_column_roles(df)
total_cells = max(1, df.shape[0] * df.shape[1])
missing_pct = df.isna().sum().sum() / total_cells * 100

kpi = st.columns(5)
kpi[0].metric("Preview Rows", f"{overview['rows']:,}")
kpi[1].metric("Columns", f"{overview['columns']:,}")
kpi[2].metric("Numerical", f"{overview['numerical_columns']:,}")
kpi[3].metric("Categorical", f"{overview['categorical_columns']:,}")
kpi[4].metric("Missing Cells", f"{missing_pct:.2f}%")

tab_cols, tab_rec, tab_stats = st.tabs(["Columns & Data Types", "Records", "Descriptive Statistics"])

with tab_cols:
    info = get_column_info(df)
    st.dataframe(info, use_container_width=True)
    if roles["datetime"]:
        st.caption(f"Detected datetime columns: {', '.join(map(str, roles['datetime']))}")
    if roles["session_guess"] or roles["item_guess"]:
        st.caption(
            f"Possible session-recommendation mapping → session: `{roles['session_guess']}`, "
            f"item: `{roles['item_guess']}`, time: `{roles['time_guess']}`"
        )

with tab_rec:
    if len(df) > 3:
        n = st.slider("Number of records to show", min_value=3, max_value=min(50, len(df)), value=min(5, len(df)))
    else:
        n = len(df)
    first, last = get_head_tail(df, n)
    left, right = st.columns(2)
    with left:
        st.caption("First records")
        st.dataframe(first, use_container_width=True)
    with right:
        st.caption("Last records in preview")
        st.dataframe(last, use_container_width=True)

with tab_stats:
    numerical, categorical = get_descriptive_stats(df)
    st.markdown("**Numerical**")
    st.dataframe(numerical, use_container_width=True)
    if not categorical.empty:
        st.markdown("**Categorical**")
        st.dataframe(categorical, use_container_width=True)
