"""Page: Dataset Quality & Cleaning — organized, dynamic 3-step interface.

Uses Person 1's chunked engine (`src/data_cleaning.py` & `src/data_quality.py`)
without modifying backend modules, and works on any dataset selected from the
landing screen, Data Explorer, or uploaded directly.
"""
from __future__ import annotations

from pathlib import Path

import hashlib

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
from src.data_quality import compare_metrics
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
MISSING_LABELS = {v: k for k, v in MISSING_STRATEGIES.items()}
OUTLIER_ACTIONS = {
    "Keep and report": "keep",
    "Clip to IQR limits": "clip",
    "Drop rows containing outliers": "drop_rows",
}
def get_metrics_from_analysis(analysis):
    """Calculate quality metrics from the chunk-based analysis result."""
    column_report = analysis["column_report"]

    rows = int(analysis["total_rows"])
    columns = len(column_report)

    missing_cells = (
        int(column_report["missing"].sum())
        if not column_report.empty else 0
    )

    duplicates = int(analysis["duplicate_rows"])

    invalid_report = analysis.get("invalid_report", pd.DataFrame())
    invalid_values = (
        int(invalid_report["count"].sum())
        if not invalid_report.empty else 0
    )

    total_cells = rows * columns

    completeness = (
        100 * (total_cells - missing_cells) / total_cells
        if total_cells else 100
    )

    uniqueness = (
        100 * (rows - duplicates) / rows
        if rows else 100
    )

    quality_score = round((completeness + uniqueness) / 2, 2)

    return {
        "rows": rows,
        "columns": columns,
        "missing_cells": missing_cells,
        "duplicates": duplicates,
        "invalid_values": invalid_values,
        "completeness": round(completeness, 2),
        "uniqueness": round(uniqueness, 2),
        "quality_score": quality_score,
    }


def analysis_report_to_text(analysis):
    """Convert chunk-based analysis results into a Markdown report."""
    metrics = get_metrics_from_analysis(analysis)

    report = [
        "# Dataset Quality Report",
        "",
        f"- Total rows: {metrics['rows']:,}",
        f"- Total columns: {metrics['columns']:,}",
        f"- Exact duplicates: {metrics['duplicates']:,}",
        f"- Missing cells: {metrics['missing_cells']:,}",
        f"- Invalid values detected: {metrics['invalid_values']:,}",
        f"- Completeness: {metrics['completeness']}%",
        f"- Uniqueness: {metrics['uniqueness']}%",
        f"- Quality Score: {metrics['quality_score']}%",
        "",
        "## Column Report",
        "",
        analysis["column_report"].to_markdown(index=False),
    ]

    invalid_report = analysis.get("invalid_report", pd.DataFrame())

    if not invalid_report.empty:
        report += [
            "",
            "## Invalid Values",
            "",
            invalid_report.to_markdown(index=False),
        ]

    return "\n".join(report)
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
src_tag = hashlib.md5(source_key.encode("utf-8")).hexdigest()[:8]  # keeps widget state per source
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
        quality = get_metrics_from_analysis(profile)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Rows", f"{profile['total_rows']:,}")
        k2.metric("Exact Duplicates", f"{profile['duplicate_rows']:,}")
        k3.metric("Chunks Scanned", f"{profile['chunks_processed']:,}")
        k4.metric("Quality Score", f"{quality['quality_score']}%")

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
            analysis_report_to_text(profile).encode("utf-8"),
            file_name=f"{source_path.stem}-quality-report.md",
            mime="text/markdown",
        )
    else:
        st.info("Click **Analyze Full Dataset** above to inspect data quality before configuring cleaning rules.")

# ================= STEP 2: Cleaning Operations =================
def _grid_selects(columns, choices, prefix, default=None, n_cols=3, fmt=None):
    """Render one dropdown per column (in a grid) and return {column: chosen label}."""
    picked: dict[str, str] = {}
    if not columns:
        return picked
    grid = st.columns(n_cols)
    for i, col in enumerate(columns):
        idx = choices.index(default) if default in choices else 0
        picked[col] = grid[i % n_cols].selectbox(
            f"`{col}`", choices, index=idx, key=f"{src_tag}_{prefix}_{col}", format_func=fmt or (lambda v: v),
        )
    return picked


with tab_clean:
    profile = st.session_state.get("dynamic_profile")
    column_report = profile["column_report"] if profile else pd.DataFrame()

    st.subheader("Configure Cleaning Pipeline")
    st.caption(
        "Every operation is a dropdown. Leave a column on its default (**No change / Keep**) to skip it — "
        "only the operations you pick are applied to the full file."
    )

    sub_txt, sub_miss, sub_types, sub_inv, sub_out, sub_dups = st.tabs([
        "1 · Text",
        "2 · Missing Values",
        "3 · Types & Replace",
        "4 · Invalid Values",
        "5 · Outliers",
        "6 · Duplicates & Columns",
    ])

    # ---- 1. Text -------------------------------------------------
    with sub_txt:
        st.markdown("**Standardize text — choose an operation for each text column**")
        if text_columns:
            text_plan = _grid_selects(text_columns, ["No change"] + list(TEXT_OPERATIONS), "txt")
        else:
            text_plan = {}
            st.caption("No text columns detected.")

        st.divider()
        st.markdown("**Placeholder symbols (e.g. N/A, ?, -)**")
        p1, p2 = st.columns([1, 2])
        placeholder_mode = p1.selectbox(
            "Action", ["Replace with missing values", "Leave as is"], key=f"{src_tag}_ph_mode",
        )
        placeholder_values = p2.text_input(
            "Symbols (comma-separated)", "N/A, NA, NaN, None, Missing, ?, Unknown, -", key=f"{src_tag}_ph_vals",
        )
        placeholder_cols = st.multiselect(
            "Columns to scan", text_columns, default=text_columns, key=f"{src_tag}_ph_cols",
        )
        apply_placeholders = placeholder_mode == "Replace with missing values"

    # ---- 2. Missing ----------------------------------------------
    with sub_miss:
        st.markdown("**Handle missing values — choose a strategy for each affected column**")
        missing_rules: dict[str, str] = {}
        missing_constants: dict[str, str] = {}
        missing_report = (
            column_report.loc[column_report["missing"] > 0]
            if not column_report.empty and "missing" in column_report.columns
            else pd.DataFrame()
        )
        if not profile:
            st.info("Run **Step 1 · Quality Analysis** first to detect columns with missing values.")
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
                cm1, cm2 = st.columns([2, 1])
                choice = cm1.selectbox(
                    f"`{col}` — {int(row['missing']):,} missing ({row['missing_%']}%)",
                    choices,
                    key=f"{src_tag}_miss_{col}",
                )
                missing_rules[col] = MISSING_STRATEGIES[choice]
                if choice == "Constant value":
                    missing_constants[col] = cm2.text_input(
                        "Fill value", value="0" if is_num else "Unknown", key=f"{src_tag}_const_{col}",
                    )

    # ---- 3. Types & replace --------------------------------------
    with sub_types:
        st.markdown("**Convert data types — choose a target type for each column**")
        conv_plan = _grid_selects(non_id_columns, ["No change"] + list(CONVERSIONS), "conv")

        st.divider()
        st.markdown("**Replace a specific value**")
        r1, r2, r3 = st.columns(3)
        replace_col = r1.selectbox("Column", ["— None —"] + non_id_columns, key=f"{src_tag}_rep_col")
        replace_old = r2.text_input("Existing value", key=f"{src_tag}_rep_old", disabled=(replace_col == "— None —"))
        replace_new = r3.text_input("Replacement value", key=f"{src_tag}_rep_new", disabled=(replace_col == "— None —"))

    # ---- 4. Invalid numeric --------------------------------------
    with sub_inv:
        st.markdown("**Invalid numeric values — choose an action for each numeric column**")
        invalid_plan: dict[str, dict[str, float]] = {}
        if not numeric_columns:
            st.caption("No numeric columns detected.")
        else:
            for col in numeric_columns:
                iv1, iv2, iv3 = st.columns([1.3, 1, 1])
                act = iv1.selectbox(
                    f"`{col}`", ["No check", "Set out-of-range to missing"], key=f"{src_tag}_inv_{col}",
                )
                if act != "No check":
                    series = pd.to_numeric(preview[col], errors="coerce").dropna()
                    lo_default = float(series.min()) if not series.empty else 0.0
                    hi_default = float(series.max()) if not series.empty else 0.0
                    lo = iv2.number_input("Min valid", value=lo_default, key=f"{src_tag}_inv_min_{col}")
                    hi = iv3.number_input("Max valid", value=hi_default, key=f"{src_tag}_inv_max_{col}")
                    invalid_plan[col] = {"min": lo, "max": hi}

    # ---- 5. Outliers ---------------------------------------------
    with sub_out:
        st.markdown("**Outliers (IQR rule) — choose an action for each numeric column**")
        outlier_plan: dict[str, str] = {}
        if not numeric_columns:
            st.caption("No numeric columns detected.")
            iqr_factor = 1.5
        else:
            if is_yoochoose:
                st.info("YooChoose outliers are detection-only to preserve event integrity.")
                out_choices = ["No detection", "Keep and report"]
            else:
                out_choices = ["No detection"] + list(OUTLIER_ACTIONS)
            iqr_factor = st.selectbox(
                "IQR multiplier", [1.0, 1.5, 2.0, 3.0], index=1, key=f"{src_tag}_iqr",
            )
            outlier_plan = _grid_selects(numeric_columns, out_choices, "out")

    # ---- 6. Duplicates & columns ---------------------------------
    with sub_dups:
        dup_default = 1 if (profile and profile["duplicate_rows"] > 0) else 0
        dup_choice = st.selectbox(
            "Exact duplicate rows",
            ["Keep duplicates", "Remove exact duplicates"],
            index=dup_default,
            key=f"{src_tag}_dup",
        )
        remove_duplicates = dup_choice == "Remove exact duplicates"

        st.divider()
        st.markdown("**Columns — keep or drop each column**")
        if is_yoochoose:
            st.info("YooChoose event columns are preserved for session recommendation compatibility.")
            drop_plan: dict[str, str] = {}
        else:
            drop_plan = _grid_selects(non_id_columns, ["Keep", "Drop"], "drop", n_cols=4)

    # ---- Plan summary --------------------------------------------
    plan_rows = []
    plan_rows += [("Text", c, op) for c, op in text_plan.items() if op != "No change"]
    plan_rows += [("Missing", c, MISSING_LABELS.get(r, r)) for c, r in missing_rules.items() if r != "keep"]
    plan_rows += [("Type", c, f"→ {t}") for c, t in conv_plan.items() if t != "No change"]
    if replace_col != "— None —" and replace_old != "":
        plan_rows.append(("Replace", replace_col, f"'{replace_old}' → '{replace_new}'"))
    plan_rows += [("Invalid", c, f"keep in [{v['min']}, {v['max']}]") for c, v in invalid_plan.items()]
    plan_rows += [("Outliers", c, a) for c, a in outlier_plan.items() if a != "No detection"]
    if remove_duplicates:
        plan_rows.append(("Duplicates", "(all rows)", "Remove exact duplicates"))
    plan_rows += [("Columns", c, "Drop") for c, a in drop_plan.items() if a == "Drop"]
    if apply_placeholders and placeholder_cols:
        plan_rows.append(("Text", f"{len(placeholder_cols)} column(s)", "Placeholder symbols → missing"))

    st.divider()
    st.markdown("**Selected operations**")
    if plan_rows:
        st.dataframe(
            pd.DataFrame(plan_rows, columns=["Category", "Column", "Operation"]),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Nothing selected yet — the cleaned file would be an unchanged copy of the source.")

    if st.button("🚀 Run Selected Cleaning Operations", type="primary", use_container_width=True):
        bad_range = [c for c, v in invalid_plan.items() if v["min"] > v["max"]]
        if bad_range:
            st.error(f"Minimum cannot be greater than maximum for: {', '.join(bad_range)}")
        else:
            options = {
                "id_columns": sorted(id_columns),
                "text": {c: TEXT_OPERATIONS[op] for c, op in text_plan.items() if op != "No change"},
                "replacements": (
                    {replace_col: {"old": replace_old, "new": replace_new}}
                    if replace_col != "— None —" and replace_old != "" else {}
                ),
                "conversions": {c: CONVERSIONS[t] for c, t in conv_plan.items() if t != "No change"},
                "invalid_numeric": invalid_plan,
                "outliers": {
                    c: {"action": "keep" if is_yoochoose else OUTLIER_ACTIONS.get(a, "keep"), "factor": float(iqr_factor)}
                    for c, a in outlier_plan.items() if a != "No detection"
                },
                "missing_constants": missing_constants,
                "placeholder_columns": placeholder_cols if apply_placeholders else [],
                "placeholder_values": [v.strip().lower() for v in placeholder_values.split(",") if v.strip()],
                "drop_columns": [c for c, a in drop_plan.items() if a == "Drop"],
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
            q_before = get_metrics_from_analysis(before_profile)
            q_after = get_metrics_from_analysis(after_profile)
            comp_df = compare_metrics(q_before["metrics"], q_after["metrics"])
            st.dataframe(comp_df, use_container_width=True)
