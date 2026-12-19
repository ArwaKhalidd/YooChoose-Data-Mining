"""Page: Dataset Quality & Cleaning — organized, dynamic 3-step interface.

Uses Person 1's chunked engine (`src/data_cleaning.py` & `src/data_quality.py`)
without modifying backend modules, and works on any dataset selected from the
landing screen, Data Explorer, or uploaded directly.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from pages._helpers import get_available_datasets, set_active_workspace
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

st.title("🧹 Data Quality & Cleaning")
st.caption(
    "Structured 3-step full-source cleaning workflow powered by chunked processing "
    "(preserves the original file untouched)."
)

# ------------------------------------------------------------------
# 0. Dynamic Source Selection (works right after Landing Gate OR Explorer)
# ------------------------------------------------------------------
available = get_available_datasets()
file_sources = {
    label: entry for label, entry in available.items()
    if entry.get("kind") == "file" and Path(entry["path"]).is_file()
}

if not file_sources:
    st.warning("No dataset file registered yet. Select or upload a dataset from the Dashboard or Data Explorer.")
    st.stop()

src_labels = list(file_sources.keys())
active_src_val = st.session_state.get("dataset_source_path")
default_idx = 0
if active_src_val:
    for idx, lbl in enumerate(src_labels):
        if str(Path(file_sources[lbl]["path"]).resolve()) == str(Path(active_src_val).resolve()):
            default_idx = idx
            break

c_sel, c_chk = st.columns([2.2, 1.0])
chosen_label = c_sel.selectbox("Active Source File for Cleaning", src_labels, index=default_idx, key="clean_src_select")
chunk_size = c_chk.selectbox(
    "Chunk size",
    [25_000, 50_000, 100_000, 200_000],
    index=2,
    format_func=lambda v: f"{v:,} rows",
)

entry = file_sources[chosen_label]
source_path = Path(entry["path"])
dataset_type = entry.get("dataset_type") or "generic"
is_yoochoose = dataset_type in {"clicks", "buys", "test"}
input_header = entry.get("header", "infer")
set_active_workspace(entry["workspace"])

output_dir = PROJECT_DIR / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)
out_stem = source_path.stem.replace("-cleaned", "")
output_path = output_dir / f"{out_stem}-cleaned.csv"

# Load bounded preview for dynamic schema discovery
try:
    if is_yoochoose and input_header == 0:
        preview = pd.read_csv(source_path, nrows=5_000)
    else:
        from src.data_loader import load_dataset
        preview = load_dataset(
            source_path,
            nrows=5_000,
            dataset_type=dataset_type if is_yoochoose else None,
        )
except Exception as exc:
    st.error(f"Could not read preview of `{source_path.name}`: {exc}")
    st.stop()

source_key = f"{source_path.resolve()}|{dataset_type}|{input_header}"
if st.session_state.get("_dynamic_source_key") != source_key:
    st.session_state["_dynamic_source_key"] = source_key
    for key in ("dynamic_profile", "dynamic_clean_result", "dynamic_after_profile"):
        st.session_state.pop(key, None)

# Quick Source Strip
m1, m2, m3, m4 = st.columns(4)
m1.metric("Source File", source_path.name)
m2.metric("Mode", f"YooChoose ({dataset_type})" if is_yoochoose else "Generic Dataset")
m3.metric("Columns", f"{len(preview.columns):,}")
m4.metric("File Size", f"{source_path.stat().st_size / (1024 * 1024):.2f} MB")

# Dynamically classify columns
all_columns = list(preview.columns)
id_columns = set(get_id_columns(preview))
text_columns = [c for c in get_text_columns(preview) if c not in id_columns]
numeric_columns = [c for c in get_numeric_columns(preview, dataset_type) if c not in id_columns]
non_id_columns = [c for c in all_columns if c not in id_columns]

# ------------------------------------------------------------------
# Organized 3-Step Tabs
# ------------------------------------------------------------------
tab_analyze, tab_clean, tab_results = st.tabs([
    "Step 1 · Quality Analysis",
    "Step 2 · Cleaning Operations",
    "Step 3 · Results & Before/After",
])

# ================= STEP 1: Quality Analysis =================
with tab_analyze:
    st.subheader("Full-Source Quality Profiling")
    if st.button("🔍 Analyze Full Dataset", type="primary"):
        progress = st.empty()
        try:
            with st.spinner("Scanning complete source file in chunks..."):
                kwargs = {"header": 0} if (is_yoochoose and input_header == 0) else {}
                profile = analyze_full_dataset(
                    source_path=source_path,
                    dataset_type=dataset_type,
                    chunksize=chunk_size,
                    progress_callback=lambda s: progress.info(
                        f"Chunks: {s['chunks_processed']:,} | Rows scanned: {s['rows_scanned']:,}"
                    ),
                    **kwargs,
                )
            st.session_state["dynamic_profile"] = profile
            for key in ("dynamic_clean_result", "dynamic_after_profile"):
                st.session_state.pop(key, None)
            progress.empty()
            st.success("Full-source quality analysis completed!")
        except Exception as exc:
            progress.empty()
            st.error(f"Analysis failed: {exc}")

    profile = st.session_state.get("dynamic_profile")
    if profile:
        column_report = profile["column_report"]
        quality = report_from_profile(profile)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Rows", f"{profile['total_rows']:,}")
        k2.metric("Exact Duplicates", f"{profile['duplicate_rows']:,}")
        k3.metric("Chunks Scanned", f"{profile['chunks_processed']:,}")
        k4.metric("Quality Score", f"{quality['metrics']['quality_score']}%")

        left_t, right_c = st.columns([1.25, 1.0])
        with left_t:
            st.dataframe(column_report, hide_index=True, use_container_width=True)
        with right_c:
            if not column_report.empty and "missing_%" in column_report.columns:
                fig_m = px.bar(
                    column_report,
                    x="column",
                    y="missing_%",
                    text_auto=".1f",
                    title="Missing Values (%) by Column",
                )
                fig_m.update_layout(height=320)
                st.plotly_chart(fig_m, use_container_width=True)

        invalid_report = profile.get("invalid_report", pd.DataFrame())
        if isinstance(invalid_report, pd.DataFrame) and not invalid_report.empty:
            st.caption("Invalid values detected")
            st.dataframe(invalid_report, hide_index=True, use_container_width=True)

        st.download_button(
            "⬇️ Download Quality Report (Markdown)",
            report_to_text(quality).encode("utf-8"),
            file_name=f"{source_path.stem}-quality-report.md",
            mime="text/markdown",
        )
    else:
        st.info("Click **Analyze Full Dataset** above to inspect data quality before configuring cleaning rules.")

# ================= STEP 2: Cleaning Operations =================
with tab_clean:
    profile = st.session_state.get("dynamic_profile")
    column_report = profile["column_report"] if profile else pd.DataFrame()

    st.subheader("Configure Cleaning Pipeline")
    st.caption("Organize your rules by category — only enabled operations are applied to the full file.")

    # Group 1: Text & Missing Values
    sub_txt, sub_types, sub_out, sub_dups = st.tabs([
        "Text & Missing",
        "Types & Values",
        "Invalid & Outliers",
        "Duplicates & Columns",
    ])

    with sub_txt:
        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Standardize Text**")
            selected_text = st.multiselect("Text columns", text_columns, key="cl_txt_cols")
            text_operation = st.selectbox("Text operation", list(TEXT_OPERATIONS), key="cl_txt_op")
            apply_text = st.checkbox("Apply text standardization", key="cl_txt_apply")
        with c_r:
            st.markdown("**Replace Placeholder Symbols**")
            placeholder_cols = st.multiselect("Columns to scan", text_columns, default=text_columns, key="cl_ph_cols")
            placeholder_values = st.text_input("Symbols (comma-separated)", "N/A, NA, NaN, None, Missing, ?, Unknown, -", key="cl_ph_vals")
            apply_placeholders = st.checkbox("Replace symbols with missing values", value=True, key="cl_ph_apply")

        st.divider()
        st.markdown("**Handle Missing Values**")
        missing_rules: dict[str, str] = {}
        missing_constants: dict[str, str] = {}
        missing_report = (
            column_report.loc[column_report["missing"] > 0]
            if not column_report.empty and "missing" in column_report.columns
            else pd.DataFrame()
        )
        if not profile:
            st.caption("Run Step 1 (Quality Analysis) to auto-detect columns with missing values.")
        elif missing_report.empty:
            st.success("No missing or placeholder values detected.")
        else:
            for _, row in missing_report.iterrows():
                col = row["column"]
                is_num = col in numeric_columns
                if col in id_columns:
                    st.caption(f"`{col}`: {int(row['missing']):,} missing — ID column (auto-imputation disabled).")
                    continue
                choices = (
                    ["Keep", "Mean", "Median", "Mode", "Constant value", "Drop rows"]
                    if is_num else ["Keep", "Mode", "Constant value", "Drop rows"]
                )
                choice = st.selectbox(
                    f"`{col}` — {int(row['missing']):,} missing ({row['missing_%']}%)",
                    choices,
                    key=f"cl_miss_{col}",
                )
                missing_rules[col] = MISSING_STRATEGIES[choice]
                if choice == "Constant value":
                    missing_constants[col] = st.text_input(
                        f"Fill value for `{col}`",
                        value="0" if is_num else "Unknown",
                        key=f"cl_const_{col}",
                    )

    with sub_types:
        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Convert Data Types**")
            conversion_cols = st.multiselect("Columns to convert", non_id_columns, key="cl_conv_cols")
            conversion_type = st.selectbox("Target type", list(CONVERSIONS), key="cl_conv_type")
            apply_conversion = st.checkbox("Apply data type conversion", key="cl_conv_apply")
        with c_r:
            st.markdown("**Replace Specific Values**")
            if non_id_columns:
                replace_col = st.selectbox("Column", non_id_columns, key="cl_rep_col")
                replace_old = st.text_input("Existing value", key="cl_rep_old")
                replace_new = st.text_input("Replacement value", key="cl_rep_new")
                apply_replacement = st.checkbox("Apply replacement", key="cl_rep_apply")
            else:
                replace_col, replace_old, replace_new, apply_replacement = None, "", "", False
                st.caption("No non-ID columns available.")

    with sub_out:
        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Handle Invalid Numeric Values**")
            if numeric_columns:
                invalid_col = st.selectbox("Numeric column", numeric_columns, key="cl_inv_col")
                minimum = st.number_input("Minimum valid value", value=-1e12, key="cl_inv_min")
                maximum = st.number_input("Maximum valid value", value=1e12, key="cl_inv_max")
                apply_invalid = st.checkbox("Replace out-of-range values with missing", key="cl_inv_apply")
            else:
                invalid_col, minimum, maximum, apply_invalid = None, 0.0, 0.0, False
                st.caption("No numeric columns detected.")
        with c_r:
            st.markdown("**Detect / Handle Outliers (IQR)**")
            if numeric_columns:
                outlier_cols = st.multiselect("Numeric columns to inspect", numeric_columns, key="cl_out_cols")
                if is_yoochoose:
                    st.info("YooChoose outliers are detection-only to preserve event integrity.")
                    outlier_action = "Keep and report"
                    st.selectbox("Outlier action", ["Keep and report"], disabled=True, key="cl_out_act_dis")
                else:
                    outlier_action = st.selectbox("Outlier action", list(OUTLIER_ACTIONS), key="cl_out_act")
                iqr_factor = st.number_input("IQR multiplier", 0.1, 10.0, 1.5, step=0.1, key="cl_iqr")
                apply_outliers = st.checkbox("Apply outlier detection/handling", key="cl_out_apply")
            else:
                outlier_cols, outlier_action, iqr_factor, apply_outliers = [], "Keep and report", 1.5, False
                st.caption("No numeric columns detected.")

    with sub_dups:
        remove_duplicates = st.checkbox(
            "Remove exact duplicate rows",
            value=bool(profile and profile["duplicate_rows"] > 0),
            key="cl_dup_rem",
        )
        if is_yoochoose:
            st.info("YooChoose event columns are preserved for session recommendation compatibility.")
            drop_columns: list[str] = []
        else:
            drop_columns = st.multiselect("Drop columns", non_id_columns, key="cl_drop_cols")

    st.divider()
    if st.button("🚀 Run Selected Cleaning Operations", type="primary", use_container_width=True):
        if apply_invalid and minimum > maximum:
            st.error("Minimum valid value cannot be greater than maximum.")
        else:
            options = {
                "id_columns": sorted(id_columns),
                "text": {c: TEXT_OPERATIONS[text_operation] for c in selected_text} if apply_text else {},
                "replacements": (
                    {replace_col: {"old": replace_old, "new": replace_new}}
                    if apply_replacement and replace_col is not None and replace_old != "" else {}
                ),
                "conversions": {c: CONVERSIONS[conversion_type] for c in conversion_cols} if apply_conversion else {},
                "invalid_numeric": (
                    {invalid_col: {"min": minimum, "max": maximum}}
                    if apply_invalid and invalid_col is not None else {}
                ),
                "outliers": (
                    {
                        c: {"action": "keep" if is_yoochoose else OUTLIER_ACTIONS[outlier_action], "factor": iqr_factor}
                        for c in outlier_cols
                    }
                    if apply_outliers else {}
                ),
                "missing_constants": missing_constants,
                "placeholder_columns": placeholder_cols if apply_placeholders else [],
                "placeholder_values": [v.strip().lower() for v in placeholder_values.split(",") if v.strip()],
                "drop_columns": drop_columns,
            }
            progress = st.empty()
            try:
                with st.spinner("Cleaning full dataset in chunks..."):
                    clean_kwargs = {"header": 0} if (is_yoochoose and input_header == 0) else {}
                    result = clean_full_dataset(
                        source_path=source_path,
                        dataset_type=dataset_type,
                        output_path=output_path,
                        chunksize=chunk_size,
                        remove_duplicates=remove_duplicates,
                        missing_rules=missing_rules,
                        progress_callback=lambda s: progress.info(
                            f"Chunks: {s['chunks_processed']:,} | Rows read: {s['input_rows']:,}"
                        ),
                        cleaning_options=options,
                        **clean_kwargs,
                    )
                st.session_state["dynamic_clean_result"] = result
                st.session_state.pop("dynamic_after_profile", None)
                progress.empty()
                st.success(f"Cleaning finished! Saved to `{result['output_path']}`. Check **Step 3 · Results & Before/After**.")
            except Exception as exc:
                progress.empty()
                st.error(f"Cleaning failed: {exc}")

# ================= STEP 3: Results & Before/After =================
with tab_results:
    result = st.session_state.get("dynamic_clean_result")
    if not result:
        st.info("No cleaning run recorded yet for this source. Configure rules in **Step 2** and run cleaning.")
    else:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Rows Before", f"{result['input_rows']:,}")
        r2.metric("Rows After", f"{result['output_rows']:,}")
        r3.metric("Rows Removed", f"{result['input_rows'] - result['output_rows']:,}")
        r4.metric("Duplicates Removed", f"{result['duplicates_removed']:,}")
        st.caption(f"Cleaned output: `{result['output_path']}`")

        d_l, d_r = st.columns(2)
        for col_box, label, key, mime in (
            (d_l, "⬇️ Download Cleaned Dataset (CSV)", "output_path", "text/csv"),
            (d_r, "⬇️ Download Cleaning Report (TXT)", "report_path", "text/plain"),
        ):
            fp = Path(result[key])
            if fp.is_file():
                col_box.download_button(label, fp.read_bytes(), file_name=fp.name, mime=mime, use_container_width=True)

        st.divider()
        st.subheader("Quality Before vs After")
        if st.button("Compare Before vs After", type="primary"):
            progress = st.empty()
            try:
                with st.spinner("Scanning cleaned file..."):
                    after_profile = analyze_full_dataset(
                        source_path=result["output_path"],
                        dataset_type=dataset_type,
                        chunksize=chunk_size,
                        header=0,
                        progress_callback=lambda s: progress.info(
                            f"Chunks: {s['chunks_processed']:,} | Rows scanned: {s['rows_scanned']:,}"
                        ),
                    )
                st.session_state["dynamic_after_profile"] = after_profile
                progress.empty()
            except Exception as exc:
                progress.empty()
                st.error(f"Comparison failed: {exc}")

        before_profile = st.session_state.get("dynamic_profile")
        after_profile = st.session_state.get("dynamic_after_profile")
        if before_profile and after_profile:
            q_before = report_from_profile(before_profile)
            q_after = report_from_profile(after_profile)
            comp_df = compare_metrics(q_before["metrics"], q_after["metrics"])
            st.dataframe(comp_df, use_container_width=True)
