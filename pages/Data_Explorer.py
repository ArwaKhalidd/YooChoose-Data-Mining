"""Page 2 - Dataset Explorer: preview loading and full-source registration."""

import hashlib
from pathlib import Path

import streamlit as st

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

# YooChoose is read from the small sample files. Generic datasets are uploaded.
DATASETS = {
    "YooChoose Clicks (sample)": ("clicks", "clicks-sample.dat"),
    "YooChoose Buys (sample)": ("buys", "buys-sample.dat"),
    "YooChoose Test (sample)": ("test", "test-sample.dat"),
    "Generic dataset (upload)": ("generic", None),
}

st.title("Dataset Explorer")
st.caption(
    "Explore a preview first. Data Quality & Cleaning can process the complete "
    "selected source file."
)

dataset_label = st.selectbox("Dataset type", list(DATASETS))
dataset_type, filename = DATASETS[dataset_label]

nrows = st.slider(
    "Maximum preview rows",
    min_value=1_000,
    max_value=100_000,
    value=10_000,
    step=1_000,
)

uploaded_file = None
if dataset_type == "generic":
    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "dat", "txt", "tsv", "xlsx", "xls"],
    )

if st.button("Load Dataset", type="primary"):
    try:
        if dataset_type == "generic":
            if uploaded_file is None:
                st.warning("Please upload a dataset first.")
                st.stop()

            file_bytes = uploaded_file.getvalue()
            safe_name = Path(uploaded_file.name).name
            digest = hashlib.sha256(file_bytes).hexdigest()[:12]
            source_path = UPLOAD_FOLDER / f"{Path(safe_name).stem}-{digest}{Path(safe_name).suffix}"
            source_path.write_bytes(file_bytes)
        else:
            source_path = SAMPLE_FOLDER / filename
            if not source_path.is_file():
                st.error(f"Sample file not found: {source_path}")
                st.stop()

        df = load_dataset(
            source_path,
            nrows=int(nrows),
            dataset_type=None if dataset_type == "generic" else dataset_type,
        )

        if df.empty:
            st.error("The selected dataset is empty.")
            st.stop()

        # Keep the preview and the full source path separately.
        st.session_state.update(
            data=df.copy(deep=True),
            dataset_type=dataset_type,
            data_is_preview=True,
            dataset_source_path=str(source_path.resolve()),
            dataset_source_name=source_path.name,
            dataset_source_is_full=True,
        )
        # A newly loaded dataset must not display stale cleaning results.
        for key in (
            "dynamic_profile",
            "dynamic_clean_result",
            "dynamic_after_profile",
            "_dynamic_source_key",
        ):
            st.session_state.pop(key, None)

        st.success(
            f"Preview loaded: {len(df):,} rows × {len(df.columns)} columns. "
            f"The full source is registered: {source_path.name}"
        )
    except Exception as error:
        st.error(f"Could not load the dataset: {error}")

df = st.session_state.get("data")
source_value = st.session_state.get("dataset_source_path")

if not isinstance(df, type(None)):
    if source_value:
        st.info(
            "The tables and statistics below describe the preview only. "
            "The Data Quality & Cleaning page scans the complete registered source."
        )
        st.caption(f"Full source: {source_value}")

    st.subheader("Dataset Overview")
    overview = get_overview(df)
    cols = st.columns(4)
    overview_items = (
        ("Preview Rows", "rows"),
        ("Columns", "columns"),
        ("Numerical", "numerical_columns"),
        ("Categorical", "categorical_columns"),
    )
    for box, (label, key) in zip(cols, overview_items):
        value = overview[key]
        box.metric(label, f"{value:,}" if isinstance(value, (int, float)) else value)

    st.subheader("Column Information")
    st.dataframe(get_column_info(df), use_container_width=True)

    st.subheader("First and Last Records")
    if len(df) > 3:
        n = st.slider(
            "Number of records to show",
            min_value=3,
            max_value=min(20, len(df)),
            value=min(5, len(df)),
        )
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

    numerical, categorical = get_descriptive_stats(df)
    st.subheader("Numerical Descriptive Statistics")
    st.dataframe(numerical, use_container_width=True)

    if not categorical.empty:
        st.subheader("Categorical Descriptive Statistics")
        st.dataframe(categorical, use_container_width=True)
else:
    st.info("Select a dataset and click Load Dataset to start exploring.")
