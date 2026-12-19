"""Page 3 - Dataset Quality & Cleaning: full-source chunk processing."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_cleaning import (
    analyze_full_dataset,
    clean_full_dataset,
    get_id_columns,
    get_numeric_columns,
    get_text_columns,
)
from src.data_quality import compare_metrics, report_from_profile, report_to_text

PROJECT_DIR = Path(__file__).resolve().parents[1]

MISSING_STRATEGIES = {
    "Keep": "keep",
    "Drop rows": "drop_rows",
    "Constant value": "constant",
    "Mean": "mean",
    "Median": "median",
    "Mode": "mode",
}
TEXT_OPERATIONS = {
    "Remove extra spaces": "remove_extra_spaces",
    "Lowercase": "lowercase",
    "Uppercase": "uppercase",
    "Title Case": "title",
}
CONVERSIONS = {"Numeric": "numeric", "String": "string", "Datetime": "datetime"}
OUTLIER_ACTIONS = {
    "Keep and report": "keep",
    "Clip to IQR limits": "clip",
    "Drop rows containing outliers": "drop_rows",
}

st.title("Data Quality & Cleaning")
st.caption(
    "Analyze and clean the complete registered source file. The preview is used "
    "to discover columns and display examples only."
)

preview = st.session_state.get("data")
dataset_type = st.session_state.get("dataset_type") or "generic"
source_value = st.session_state.get("dataset_source_path")

if not isinstance(preview, pd.DataFrame) or not source_value:
    st.warning("Load a dataset from Dataset Explorer first.")
    st.stop()

source_path = Path(source_value)
if not source_path.is_file():
    st.error(f"Source file not found: {source_path}")
    st.stop()

is_yoochoose = dataset_type in {"clicks", "buys", "test"}
output_dir = PROJECT_DIR / "data" / "processed"
output_path = output_dir / f"{source_path.stem}-cleaned.csv"

source_key = f"{source_path.resolve()}|{dataset_type}"
if st.session_state.get("_dynamic_source_key") != source_key:
    st.session_state["_dynamic_source_key"] = source_key
    for key in ("dynamic_profile", "dynamic_clean_result", "dynamic_after_profile"):
        st.session_state.pop(key, None)

# ------------------------------------------------------------------
# 1. Overview
# ------------------------------------------------------------------
st.header("1. Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Preview rows", f"{len(preview):,}")
c2.metric("Columns", f"{len(preview.columns):,}")
c3.metric("Source size", f"{source_path.stat().st_size / (1024 * 1024):.2f} MB")
st.write(f"**Source file:** `{source_path.name}`")
st.write(f"**Dataset mode:** {'YooChoose sample' if is_yoochoose else 'Generic upload'}")

chunk_size = st.selectbox(
    "Chunk size",
    [25_000, 50_000, 100_000, 200_000],
    index=2,
    format_func=lambda value: f"{value:,} rows",
)

# ------------------------------------------------------------------
# 2. Full-source analysis
# ------------------------------------------------------------------
st.header("2. Full Dataset Quality Analysis")
if st.button("Analyze Full Dataset", type="primary"):
    progress = st.empty()
    try:
        with st.spinner("Scanning the complete source file..."):
            profile = analyze_full_dataset(
                source_path=source_path,
                dataset_type=dataset_type,
                chunksize=chunk_size,
                progress_callback=lambda state: progress.info(
                    f"Chunks: {state['chunks_processed']:,} | "
                    f"Rows scanned: {state['rows_scanned']:,}"
                ),
            )
        st.session_state["dynamic_profile"] = profile
        for key in ("dynamic_clean_result", "dynamic_after_profile"):
            st.session_state.pop(key, None)
        progress.empty()
        st.success("Full-source analysis completed.")
    except Exception as exc:
        progress.empty()
        st.error(f"Analysis failed: {exc}")

profile = st.session_state.get("dynamic_profile")
if not profile:
    st.info("Run full dataset analysis to see the report and cleaning options.")
    st.stop()

column_report = profile["column_report"]
quality = report_from_profile(profile)

st.subheader("Complete Dataset Quality Report")
metrics = st.columns(4)
metrics[0].metric("Total rows", f"{profile['total_rows']:,}")
metrics[1].metric("Exact duplicate rows", f"{profile['duplicate_rows']:,}")
metrics[2].metric("Chunks scanned", f"{profile['chunks_processed']:,}")
metrics[3].metric("Quality score", f"{quality['metrics']['quality_score']}%")

st.dataframe(column_report, hide_index=True, use_container_width=True)
invalid_report = profile.get("invalid_report", pd.DataFrame())
if isinstance(invalid_report, pd.DataFrame) and not invalid_report.empty:
    st.caption("Invalid values detected")
    st.dataframe(invalid_report, hide_index=True, use_container_width=True)

st.download_button(
    "Download quality report",
    report_to_text(quality).encode("utf-8"),
    file_name=f"{source_path.stem}-quality-report.md",
    mime="text/markdown",
)

# Column controls are discovered dynamically from the preview schema.
all_columns = list(preview.columns)
id_columns = set(get_id_columns(preview))
text_columns = [c for c in get_text_columns(preview) if c not in id_columns]
numeric_columns = [c for c in get_numeric_columns(preview, dataset_type) if c not in id_columns]
non_id_columns = [c for c in all_columns if c not in id_columns]

# ------------------------------------------------------------------
# 3. Cleaning options
# ------------------------------------------------------------------
st.header("3. Data Cleaning Operations")
st.caption("Only selected operations are applied to the complete source.")

with st.expander("A. Standardize Text"):
    selected_text = st.multiselect("Text columns", text_columns)
    text_operation = st.selectbox("Text operation", list(TEXT_OPERATIONS))
    apply_text = st.checkbox("Apply text standardization")

with st.expander("B. Replace Missing Symbols"):
    placeholder_cols = st.multiselect(
        "Columns to scan for placeholder symbols",
        text_columns,
        default=text_columns,
    )
    placeholder_values = st.text_input(
        "Symbols (comma-separated)",
        "N/A, NA, NaN, None, Missing, ?, Unknown, -",
    )
    apply_placeholders = st.checkbox(
        "Replace selected symbols with missing values", value=True
    )

with st.expander("C. Handle Missing Values", expanded=True):
    missing_rules = {}
    missing_constants = {}
    missing_report = (
        column_report.loc[column_report["missing"] > 0]
        if not column_report.empty and "missing" in column_report.columns
        else pd.DataFrame()
    )

    if missing_report.empty:
        st.success("No missing or common placeholder values were detected.")
    else:
        st.write("Choose a strategy for each column with missing values.")
        for _, row in missing_report.iterrows():
            col = row["column"]
            is_num = col in numeric_columns
            if col in id_columns:
                st.caption(
                    f"{col}: {int(row['missing']):,} missing — "
                    "ID column; automatic imputation is disabled."
                )
                continue

            choices = (
                ["Keep", "Mean", "Median", "Mode", "Constant value", "Drop rows"]
                if is_num
                else ["Keep", "Mode", "Constant value", "Drop rows"]
            )
            choice = st.selectbox(
                f"{col} — {int(row['missing']):,} missing ({row['missing_%']}%)",
                choices,
                key=f"dyn_missing_{col}",
            )
            missing_rules[col] = MISSING_STRATEGIES[choice]
            if choice == "Constant value":
                missing_constants[col] = st.text_input(
                    f"Fill value for {col}",
                    value="0" if is_num else "Unknown",
                    key=f"dyn_constant_{col}",
                )

with st.expander("D. Convert Data Types"):
    conversion_cols = st.multiselect("Columns to convert", non_id_columns)
    conversion_type = st.selectbox("Convert selected columns to", list(CONVERSIONS))
    apply_conversion = st.checkbox("Apply data type conversion")

with st.expander("E. Replace Specific Values"):
    replaceable_columns = [c for c in all_columns if c not in id_columns]
    if replaceable_columns:
        replace_col = st.selectbox("Column", replaceable_columns, key="dyn_replace_col")
        replace_old = st.text_input("Existing value")
        replace_new = st.text_input("Replacement value")
        apply_replacement = st.checkbox("Apply this replacement")
    else:
        replace_col, replace_old, replace_new, apply_replacement = None, "", "", False
        st.caption("No non-ID columns are available.")

with st.expander("F. Handle Invalid Numeric Values"):
    if numeric_columns:
        invalid_col = st.selectbox("Numeric column", numeric_columns, key="dyn_invalid_col")
        minimum = st.number_input("Minimum valid value", value=-1e12)
        maximum = st.number_input("Maximum valid value", value=1e12)
        apply_invalid = st.checkbox("Replace values outside this range with missing")
    else:
        invalid_col, minimum, maximum, apply_invalid = None, 0.0, 0.0, False
        st.caption("No numeric columns were detected in the preview.")

with st.expander("G. Detect / Handle Outliers (IQR)"):
    if numeric_columns:
        outlier_cols = st.multiselect("Numeric columns to inspect", numeric_columns)
        if is_yoochoose:
            st.info(
                "YooChoose outliers are detection-only to preserve event and "
                "purchase data. Values will not be clipped or removed."
            )
            outlier_action = "Keep and report"
            st.selectbox(
                "Outlier action",
                ["Keep and report"],
                disabled=True,
            )
        else:
            outlier_action = st.selectbox("Outlier action", list(OUTLIER_ACTIONS))
        iqr_factor = st.number_input("IQR multiplier", 0.1, 10.0, 1.5, step=0.1)
        apply_outliers = st.checkbox("Apply outlier detection")
    else:
        outlier_cols, outlier_action, iqr_factor, apply_outliers = [], "Keep and report", 1.5, False
        st.caption("No numeric columns were detected in the preview.")

with st.expander("H. Remove Duplicates / Drop Columns"):
    remove_duplicates = st.checkbox(
        "Remove exact duplicate rows",
        value=profile["duplicate_rows"] > 0,
    )
    if is_yoochoose:
        st.info(
            "YooChoose event columns are preserved to keep the dataset schema "
            "usable for session-based recommendation."
        )
        drop_columns = []
    else:
        drop_columns = st.multiselect("Drop columns", non_id_columns)

# ------------------------------------------------------------------
# 4. Run cleaning
# ------------------------------------------------------------------
st.header("4. Run Cleaning")
st.warning(
    "Mean is calculated exactly while streaming. Median, mode, and IQR limits "
    "are estimated from a bounded sample to control memory use."
)

if st.button("Run Selected Cleaning Operations", type="primary"):
    if apply_invalid and minimum > maximum:
        st.error("Minimum valid value must be less than or equal to maximum.")
        st.stop()

    options = {
        "id_columns": sorted(id_columns),
        "text": (
            {c: TEXT_OPERATIONS[text_operation] for c in selected_text}
            if apply_text else {}
        ),
        "replacements": (
            {replace_col: {"old": replace_old, "new": replace_new}}
            if apply_replacement and replace_col is not None and replace_old != ""
            else {}
        ),
        "conversions": (
            {c: CONVERSIONS[conversion_type] for c in conversion_cols}
            if apply_conversion else {}
        ),
        "invalid_numeric": (
            {invalid_col: {"min": minimum, "max": maximum}}
            if apply_invalid and invalid_col is not None else {}
        ),
        "outliers": (
            {
                c: {
                    "action": "keep" if is_yoochoose else OUTLIER_ACTIONS[outlier_action],
                    "factor": iqr_factor,
                }
                for c in outlier_cols
            }
            if apply_outliers else {}
        ),
        "missing_constants": missing_constants,
        "placeholder_columns": placeholder_cols if apply_placeholders else [],
        "placeholder_values": [
            value.strip().lower()
            for value in placeholder_values.split(",")
            if value.strip()
        ],
        "drop_columns": drop_columns,
    }

    progress = st.empty()
    try:
        with st.spinner("Cleaning the complete source file in chunks..."):
            result = clean_full_dataset(
                source_path=source_path,
                dataset_type=dataset_type,
                output_path=output_path,
                chunksize=chunk_size,
                remove_duplicates=remove_duplicates,
                missing_rules=missing_rules,
                progress_callback=lambda state: progress.info(
                    f"Chunks processed: {state['chunks_processed']:,} | "
                    f"Rows read: {state['input_rows']:,}"
                ),
                cleaning_options=options,
            )
        st.session_state["dynamic_clean_result"] = result
        st.session_state.pop("dynamic_after_profile", None)
        progress.empty()
        st.success("Cleaning completed.")
    except Exception as exc:
        progress.empty()
        st.error(f"Cleaning failed: {exc}")

# ------------------------------------------------------------------
# 5. Results and before/after comparison
# ------------------------------------------------------------------
result = st.session_state.get("dynamic_clean_result")
if result:
    st.header("5. Cleaning Results")
    result_cols = st.columns(4)
    result_cols[0].metric("Rows before", f"{result['input_rows']:,}")
    result_cols[1].metric("Rows after", f"{result['output_rows']:,}")
    result_cols[2].metric(
        "Rows removed",
        f"{result['input_rows'] - result['output_rows']:,}",
    )
    result_cols[3].metric("Duplicates removed", f"{result['duplicates_removed']:,}")
    st.write(f"**Output:** `{result['output_path']}`")

    for label, key, mime in (
        ("Download cleaned dataset", "output_path", "text/csv"),
        ("Download cleaning report", "report_path", "text/plain"),
    ):
        file_path = Path(result[key])
        if file_path.is_file():
            st.download_button(
                label,
                file_path.read_bytes(),
                file_name=file_path.name,
                mime=mime,
            )

    st.subheader("Quality Before vs. After")
    if st.button("Analyze cleaned file and compare"):
        progress = st.empty()
        try:
            with st.spinner("Scanning the cleaned file..."):
                after_profile = analyze_full_dataset(
                    source_path=result["output_path"],
                    dataset_type=dataset_type,
                    chunksize=chunk_size,
                    # The cleaned output is written as a CSV WITH a header.
                    # Raw YooChoose .dat files have no header, so override the
                    # loader's default header=None for this comparison only.
                    header=0,
                    progress_callback=lambda state: progress.info(
                        f"Chunks: {state['chunks_processed']:,} | "
                        f"Rows scanned: {state['rows_scanned']:,}"
                    ),
                )
            st.session_state["dynamic_after_profile"] = after_profile
            progress.empty()
        except Exception as exc:
            progress.empty()
            st.error(f"Comparison failed: {exc}")

    after_profile = st.session_state.get("dynamic_after_profile")
    if after_profile:
        after_quality = report_from_profile(after_profile)
        comparison = compare_metrics(quality["metrics"], after_quality["metrics"])
        st.dataframe(comparison, use_container_width=True)
