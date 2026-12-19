"""Page: Dynamic Export Datasets, Analysis Results, Models & PDF Reports (Person 5)."""
from __future__ import annotations

from pathlib import Path
import streamlit as st

from pages._helpers import (
    PROCESSED_DIR,
    PROJECT_DIR,
    REPORT_DIR,
    SESSIONREC_TABLES,
    get_active_workspace,
    get_available_datasets,
    load_entry_dataframe,
    set_active_workspace,
)
from report_generator import (
    collect_report_context,
    generate_markdown_report,
    generate_pdf_report,
)

st.title("📥 Export, Downloads & PDF Report Generation")
st.caption(
    "Dynamically export cleaned datasets, analysis results, trained models (session & tabular ML), "
    "and auto-generated PDF/Markdown reports for ANY active dataset workspace."
)

datasets = get_available_datasets()
active_df = None
active_name = "Active Workspace"
if datasets:
    ws_options = {label: entry["workspace"] for label, entry in datasets.items()}
    ws_labels = list(ws_options.keys())
    cur_ws, _ = get_active_workspace()
    default_idx = 0
    for idx, lbl in enumerate(ws_labels):
        if ws_options[lbl].resolve() == cur_ws.resolve():
            default_idx = idx
            break
    chosen_ds = st.selectbox("Active Dataset Workspace", ws_labels, index=default_idx, key="exp_ws_selector")
    set_active_workspace(ws_options[chosen_ds])
    active_name = chosen_ds
    try:
        active_df = load_entry_dataframe(datasets[chosen_ds], nrows=100_000)
    except Exception:
        active_df = None

ws_dir, model_dir = get_active_workspace()
st.caption(f"Workspace directory: `{ws_dir}`")


def _download_row(label: str, path: Path, mime: str, col) -> None:
    if path.is_file():
        size_mb = path.stat().st_size / (1024 * 1024)
        col.download_button(
            label=f"⬇️ {label} ({size_mb:.2f} MB)" if size_mb >= 0.05 else f"⬇️ {label}",
            data=path.read_bytes(),
            file_name=path.name,
            mime=mime,
            use_container_width=True,
        )
    else:
        col.button(f"⚠️ {label} (Not generated)", disabled=True, use_container_width=True)


# ------------------------------------------------------------------
# 1. Dynamic PDF & Markdown Report Generation
# ------------------------------------------------------------------
st.subheader("1. Dynamic Full Report & PDF Generation (Bonus)")
ctx = collect_report_context(
    base_dir=PROJECT_DIR,
    workspace_dir=ws_dir,
    model_dir=model_dir,
    active_df=active_df,
    dataset_name=active_name,
)
md_text = generate_markdown_report(ctx)

c_pdf, c_md = st.columns(2)
with c_pdf:
    pdf_filename = f"{ws_dir.name}_report.pdf"
    if st.button("Generate PDF Report for Active Workspace", type="primary", use_container_width=True):
        try:
            with st.spinner("Generating multi-page PDF report..."):
                out_pdf = (
                    REPORT_DIR / "yoochoose_full_report.pdf"
                    if ws_dir.resolve() == PROCESSED_DIR.resolve()
                    else ws_dir / pdf_filename
                )
                pdf_bytes = generate_pdf_report(ctx, output_path=out_pdf)
                st.session_state[f"pdf_bytes_{ws_dir.name}"] = pdf_bytes
            st.success(f"PDF report generated ({len(pdf_bytes):,} bytes) -> `{out_pdf}`.")
        except Exception as exc:
            st.error(f"PDF generation failed: {exc}")

    pdf_bytes = st.session_state.get(f"pdf_bytes_{ws_dir.name}")
    default_pdf = (
        REPORT_DIR / "yoochoose_full_report.pdf"
        if ws_dir.resolve() == PROCESSED_DIR.resolve()
        else ws_dir / pdf_filename
    )
    if not pdf_bytes and default_pdf.is_file():
        pdf_bytes = default_pdf.read_bytes()

    if pdf_bytes:
        st.download_button(
            f"⬇️ Download PDF Report ({default_pdf.name})",
            data=pdf_bytes,
            file_name=default_pdf.name,
            mime="application/pdf",
            use_container_width=True,
        )

with c_md:
    st.download_button(
        f"⬇️ Download Markdown Report ({ws_dir.name}_report.md)",
        data=md_text.encode("utf-8"),
        file_name=f"{ws_dir.name}_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    with st.expander("Preview Markdown Report"):
        st.markdown(md_text)

st.divider()

# ------------------------------------------------------------------
# 2. Cleaned & Preprocessed Datasets
# ------------------------------------------------------------------
st.subheader("2. Cleaned & Preprocessed Datasets")
clean_res = st.session_state.get("dynamic_clean_result")
cleaned_active_path = (
    Path(clean_res["output_path"])
    if isinstance(clean_res, dict) and clean_res.get("output_path")
    else ws_dir / "clicks-sample-cleaned.csv"
)

d1, d2, d3 = st.columns(3)
_download_row("Cleaned Dataset CSV", cleaned_active_path, "text/csv", d1)
_download_row("Session Train Split CSV", ws_dir / "train.csv", "text/csv", d2)
_download_row("Session Test Split CSV", ws_dir / "test.csv", "text/csv", d3)

d4, d5, d6 = st.columns(3)
_download_row("Tabular Train Split CSV", ws_dir / "tabular_train.csv", "text/csv", d4)
_download_row("Tabular Test Split CSV", ws_dir / "tabular_test.csv", "text/csv", d5)
_download_row("Event Features CSV", ws_dir / "features_events.csv", "text/csv", d6)

st.divider()

# ------------------------------------------------------------------
# 3. Analysis Results & Model Evaluation
# ------------------------------------------------------------------
st.subheader("3. Analysis Results & Model Evaluation")
a1, a2, a3 = st.columns(3)
_download_row("Frequent Patterns CSV", ws_dir / "frequent_patterns.csv", "text/csv", a1)
_download_row("Session Model Comparison JSON", ws_dir / "model_comparison.json", "application/json", a2)
_download_row("Tabular ML Results JSON", ws_dir / "tabular_ml_results.json", "application/json", a3)

a4, a5, a6 = st.columns(3)
_download_row("Preprocessing Summary JSON", ws_dir / "preprocessing_summary.json", "application/json", a4)
_download_row("Pattern Results JSON", ws_dir / "pattern_model_results.json", "application/json", a5)
_download_row("GRU Results JSON", ws_dir / "gru_model_results.json", "application/json", a6)

if ws_dir.resolve() == PROCESSED_DIR.resolve() and SESSIONREC_TABLES.is_dir():
    eda_csvs = sorted(SESSIONREC_TABLES.glob("*.csv"))
    if eda_csvs:
        with st.expander(f"Default EDA Summary Tables ({len(eda_csvs)} CSV files)"):
            chosen_eda_csv = st.selectbox("Select EDA table", [p.name for p in eda_csvs])
            chosen_path = SESSIONREC_TABLES / chosen_eda_csv
            st.download_button(
                f"⬇️ Download {chosen_eda_csv}",
                data=chosen_path.read_bytes(),
                file_name=chosen_eda_csv,
                mime="text/csv",
            )

st.divider()

# ------------------------------------------------------------------
# 4. Trained Model Downloads
# ------------------------------------------------------------------
st.subheader("4. Trained Model Downloads")
m1, m2, m3 = st.columns(3)
_download_row("GRU PyTorch Checkpoint (.pt)", model_dir / "gru_next_item.pt", "application/octet-stream", m1)
_download_row("Pattern Recommender (.pkl)", ws_dir / "pattern_recommender.pkl", "application/octet-stream", m2)
_download_row("Best Tabular ML Model (.pkl)", ws_dir / "best_tabular_model.pkl", "application/octet-stream", m3)

m4, m5, m6 = st.columns(3)
_download_row("PrefixSpan Rules (.pkl)", ws_dir / "rules.pkl", "application/octet-stream", m4)
_download_row("Item Encoder (item2idx.json)", ws_dir / "item2idx.json", "application/json", m5)
_download_row("Ensemble Results (.json)", ws_dir / "ensemble_results.json", "application/json", m6)
