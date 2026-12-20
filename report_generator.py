"""
report_generator.py - Person 5
------------------------------
Collects dataset, preprocessing, mining, deep learning, ensemble, tabular ML,
and evaluation artifacts from any active workspace into structured Markdown
and multi-page PDF reports (via Matplotlib PdfPages).
"""
from __future__ import annotations

import io
import json
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _read_text(path: Path) -> str:
    if path.is_file():
        try:
            return path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""
    return ""


def collect_report_context(
    base_dir: Path | str = BASE_DIR,
    workspace_dir: Path | str | None = None,
    model_dir: Path | str | None = None,
    active_df: pd.DataFrame | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    """Load available pipeline metrics and metadata from the active workspace."""
    base = Path(base_dir)
    ws = Path(workspace_dir) if workspace_dir else base / "data" / "processed"
    models_dir = Path(model_dir) if model_dir else (
        base / "models" if ws.resolve() == (base / "data" / "processed").resolve() else ws / "models"
    )
    reports_dir = base / "reports"

    dataset_overview: dict[str, Any] = {}
    if isinstance(active_df, pd.DataFrame) and not active_df.empty:
        total_cells = int(active_df.shape[0] * active_df.shape[1])
        missing_cells = int(active_df.isna().sum().sum())
        dataset_overview = {
            "name": dataset_name or "Active Dataset",
            "rows": int(len(active_df)),
            "columns": int(len(active_df.columns)),
            "numeric_columns": int(len(active_df.select_dtypes(include="number").columns)),
            "missing_pct": round((missing_cells / total_cells * 100) if total_cells else 0.0, 2),
            "column_names": [str(c) for c in active_df.columns[:20]],
        }

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": dataset_name or "YooChoose / Active Workspace",
        "dataset_overview": dataset_overview,
        "preprocessing": _read_json(ws / "preprocessing_summary.json"),
        "schema": _read_json(ws / "schema.json"),
        "pattern_results": _read_json(ws / "pattern_model_results.json"),
        "gru_results": _read_json(ws / "gru_model_results.json")
        or _read_json(models_dir / "gru_metadata.json"),
        "ensemble_results": _read_json(ws / "ensemble_results.json"),
        "model_comparison": _read_json(ws / "model_comparison.json"),
        "tabular_ml": _read_json(ws / "tabular_ml_results.json"),
        "cleaning_report": _read_text(ws / "clicks-sample-cleaned-report.txt"),
        "quality_report": _read_text(reports_dir / "data_quality_report.txt"),
    }


def generate_markdown_report(context: dict[str, Any]) -> str:
    """Build a comprehensive Markdown summary for any dataset & workspace."""
    pre = context.get("preprocessing", {})
    comp = context.get("model_comparison", {})
    gru = context.get("gru_results", {})
    ens = context.get("ensemble_results", {})
    tab = context.get("tabular_ml", {})
    ov = context.get("dataset_overview", {})

    lines = [
        f"# Data Analysis & Recommendation Report — {context.get('dataset_name', 'Dataset')}",
        f"_Generated on {context.get('generated_at', '')}_",
        "",
    ]

    if ov:
        lines.extend([
            "## 1. Active Dataset Overview",
            f"- **Dataset:** {ov.get('name', 'N/A')}",
            f"- **Rows:** {ov.get('rows', 0):,} | **Columns:** {ov.get('columns', 0):,}",
            f"- **Numeric Columns:** {ov.get('numeric_columns', 0):,} | **Missing Values:** {ov.get('missing_pct', 0)}%",
            "",
        ])

    lines.append("## 2. Session Preprocessing & Temporal Split")
    if pre:
        schema = context.get("schema", {})
        if schema:
            lines.append(
                f"- **Mapped Columns:** session=`{schema.get('session_col')}`, "
                f"item=`{schema.get('item_col')}`, time=`{schema.get('time_col') or 'row_order'}`"
            )
        lines.extend([
            f"- **Raw Events:** {pre.get('raw_events', 0):,} ({pre.get('raw_sessions', 0):,} sessions)",
            f"- **Filtered Events:** {pre.get('filtered_events', 0):,} ({pre.get('filtered_sessions', 0):,} sessions)",
            f"- **Encoded Unique Items:** {pre.get('n_items', 0):,}",
            f"- **Train Split:** {pre.get('train_sessions', 0):,} sessions / {pre.get('train_events', 0):,} events",
            f"- **Validation Split:** {pre.get('val_sessions', 0):,} sessions / {pre.get('val_events', 0):,} events",
            f"- **Test Split:** {pre.get('test_sessions', 0):,} sessions / {pre.get('test_events', 0):,} events",
        ])
    else:
        lines.append("- Session preprocessing summary is not available for this workspace yet.")

    lines.extend(["", "## 3. Session Recommendation Model Comparison (Test Set, K=10)"])
    rows = comp.get("comparison", [])
    if rows:
        lines.extend([
            "| Model | HitRate@10 | Recall@10 | MRR@10 | Cases | Time (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for row in rows:
            lines.append(
                f"| {row['model']} | {row['HitRate@10']:.4f} | {row['Recall@10']:.4f} | "
                f"{row['MRR@10']:.4f} | {row['n_cases']} | {row['eval_seconds']:.2f} |"
            )
    else:
        lines.append("- No session model comparison results available yet.")

    if tab and tab.get("models"):
        lines.extend([
            "",
            f"## 4. Tabular ML Evaluation ({tab.get('task_type', 'ML').title()} on `{tab.get('target')}`)",
            f"- **Best Model:** {tab.get('best_model', 'N/A')}",
        ])
        metric_cols = [k for k in tab["models"][0].keys() if k != "model"]
        lines.append("| Model | " + " | ".join(metric_cols) + " |")
        lines.append("| --- | " + " | ".join(["---:"] * len(metric_cols)) + " |")
        for mrow in tab["models"]:
            vals = " | ".join(
                f"{mrow[c]:.4f}" if isinstance(mrow[c], float) else str(mrow[c]) for c in metric_cols
            )
            lines.append(f"| {mrow['model']} | {vals} |")

        details = tab.get("details") or {}
        if details:
            lines.extend(["", "### Classification Diagnostics (Confusion Matrix & ROC-AUC)"])
            for mname, det in details.items():
                roc = det.get("roc") or {}
                auc_str = f"{roc['auc']:.4f}" if isinstance(roc.get("auc"), (int, float)) else "N/A"
                lines.append(f"- **{mname}:** ROC-AUC=`{auc_str}`, CM=`{det.get('confusion_matrix')}`")

    if gru:
        best_hp = gru.get("best_hyperparameters", {})
        lines.extend([
            "",
            "## 5. Deep Learning (GRU) Configuration",
            f"- **Embedding Dim:** {best_hp.get('embed_dim', gru.get('embed_dim', 'N/A'))}",
            f"- **Hidden Dim:** {best_hp.get('hidden_dim', gru.get('hidden_dim', 'N/A'))}",
            f"- **Learning Rate:** {best_hp.get('lr', 'N/A')}",
            f"- **Max Sequence Length:** {gru.get('max_seq_len', 'N/A')}",
            f"- **Best Val MRR@10:** {gru.get('best_val_mrr10', 0):.4f}",
        ])

    if ens and ens.get("best_weights"):
        bw = ens["best_weights"]
        lines.extend([
            "",
            "## 6. Rank-Fusion Ensemble Weights",
            f"- **Pattern Weight:** {bw.get('pattern_weight', 0.5):.2f}",
            f"- **GRU Weight:** {bw.get('gru_weight', 0.5):.2f}",
        ])

    if comp.get("observations"):
        lines.extend(["", "## 7. Key Findings"])
        lines.extend(f"- {item}" for item in comp["observations"])

    if comp.get("limitations"):
        lines.extend(["", "## 8. Limitations"])
        lines.extend(f"- {item}" for item in comp["limitations"])

    return "\n".join(lines) + "\n"


def _add_page_header(fig: plt.Figure, title: str, subtitle: str = "") -> None:
    fig.text(0.06, 0.94, title, fontsize=15, fontweight="bold", color="#1E293B")
    if subtitle:
        fig.text(0.06, 0.91, subtitle, fontsize=9.5, color="#64748B")
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.895, 0.895], color="#CBD5E1", linewidth=1.0))


def _render_overview_page(pdf: PdfPages, context: dict[str, Any]) -> None:
    pre = context.get("preprocessing", {})
    comp = context.get("model_comparison", {})
    tab = context.get("tabular_ml", {})
    ov = context.get("dataset_overview", {})
    best = comp.get("best_model", {})

    fig = plt.figure(figsize=(8.27, 11.69))
    _add_page_header(
        fig,
        f"Analysis & Recommendation Report — {context.get('dataset_name', 'Dataset')}",
        f"Generated: {context.get('generated_at', '')}",
    )

    y = 0.84
    fig.text(0.06, y, "1. Executive Summary & KPIs", fontsize=12, fontweight="bold", color="#0F172A")
    y -= 0.032

    kpi_lines: list[str] = []
    if ov:
        kpi_lines.append(
            f"Active Dataset Rows: {ov.get('rows', 0):,} | Columns: {ov.get('columns', 0):,} | Missing: {ov.get('missing_pct', 0)}%"
        )
    if best:
        kpi_lines.extend([
            f"Best Session Model: {best.get('model', 'N/A')}",
            f"Best Test MRR@10: {best.get('MRR@10', 0):.4f}   |   Best Test Recall@10: {best.get('Recall@10', 0):.4f}",
            f"Rule Coverage on Test Sessions: {comp.get('pattern_rule_coverage', 0) * 100:.1f}%",
        ])
    if pre:
        kpi_lines.extend([
            f"Raw Events: {pre.get('raw_events', 0):,}   |   Raw Sessions: {pre.get('raw_sessions', 0):,}",
            f"Filtered Events: {pre.get('filtered_events', 0):,}   |   Filtered Sessions: {pre.get('filtered_sessions', 0):,}",
            f"Encoded Items Vocabulary: {pre.get('n_items', 0):,}",
        ])
    if tab and tab.get("best_model"):
        kpi_lines.append(
            f"Tabular ML ({tab.get('task_type', '')} on '{tab.get('target')}'): Best = {tab.get('best_model')}"
        )
    if not kpi_lines:
        kpi_lines.append("Run EDA, Preprocessing, or ML Models to populate dataset KPIs.")

    for line in kpi_lines:
        fig.text(0.08, y, f"• {line}", fontsize=10, color="#334155")
        y -= 0.025

    if pre:
        y -= 0.015
        fig.text(0.06, y, "2. Temporal Train / Validation / Test Split", fontsize=12, fontweight="bold", color="#0F172A")
        ax = fig.add_axes([0.10, 0.40, 0.80, 0.21])
        splits = ["Train", "Validation", "Test"]
        sess_counts = [
            pre.get("train_sessions", 0),
            pre.get("val_sessions", 0),
            pre.get("test_sessions", 0),
        ]
        bars = ax.bar(splits, sess_counts, color=["#2563EB", "#0EA5E9", "#10B981"], width=0.5)
        ax.set_title("Sessions per Temporal Split", fontsize=11, pad=10)
        ax.set_ylabel("Number of Sessions", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, sess_counts):
            ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

        period_y = 0.33
        train_p = pre.get("train_period", ["N/A", "N/A"])
        test_p = pre.get("test_period", ["N/A", "N/A"])
        fig.text(0.08, period_y, f"• Train Period: {train_p[0]}  ->  {train_p[1]}", fontsize=9, color="#475569")
        fig.text(0.08, period_y - 0.024, f"• Test Period:  {test_p[0]}  ->  {test_p[1]}", fontsize=9, color="#475569")

    cleaning_text = context.get("cleaning_report", "").strip()
    if cleaning_text:
        fig.text(0.06, 0.26, "3. Cleaning Report Snapshot", fontsize=12, fontweight="bold", color="#0F172A")
        wrapped = []
        for raw_line in cleaning_text.splitlines()[:10]:
            wrapped.extend(textwrap.wrap(raw_line, width=88) or [""])
        fig.text(0.08, 0.23, "\n".join(wrapped[:11]), fontsize=8.5, family="monospace", va="top", color="#334155")

    pdf.savefig(fig)
    plt.close(fig)


def _render_models_page(pdf: PdfPages, context: dict[str, Any]) -> None:
    comp = context.get("model_comparison", {})
    gru = context.get("gru_results", {})
    tab = context.get("tabular_ml", {})
    rows = comp.get("comparison", [])
    tab_rows = tab.get("models", [])

    if not rows and not tab_rows:
        return

    fig = plt.figure(figsize=(8.27, 11.69))
    _add_page_header(fig, "Model Evaluation & Comparison", f"Workspace: {context.get('dataset_name', 'Active')}")

    if rows:
        ax_tbl = fig.add_axes([0.06, 0.65, 0.88, 0.21])
        ax_tbl.axis("off")
        col_labels = ["Model", "HitRate@10", "Recall@10", "MRR@10", "Cases", "Time (s)"]
        cell_text = [
            [
                r["model"],
                f"{r['HitRate@10']:.4f}",
                f"{r['Recall@10']:.4f}",
                f"{r['MRR@10']:.4f}",
                f"{r['n_cases']:,}",
                f"{r['eval_seconds']:.2f}",
            ]
            for r in rows
        ]
        table = ax_tbl.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        table.scale(1, 1.5)
        for (r_idx, _), cell in table.get_celld().items():
            if r_idx == 0:
                cell.set_facecolor("#1E293B")
                cell.set_text_props(color="white", fontweight="bold")
            elif r_idx == 1:
                cell.set_facecolor("#ECFDF5")

        ax_bar = fig.add_axes([0.12, 0.36, 0.80, 0.22])
        names = [r["model"].replace(" (PrefixSpan)", "").replace(" (Deep Learning)", "") for r in rows]
        recalls = [r["Recall@10"] for r in rows]
        mrrs = [r["MRR@10"] for r in rows]
        x = list(range(len(names)))
        width = 0.36
        ax_bar.bar([i - width / 2 for i in x], recalls, width=width, label="Recall@10", color="#2563EB")
        ax_bar.bar([i + width / 2 for i in x], mrrs, width=width, label="MRR@10", color="#10B981")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(names, rotation=15, ha="right", fontsize=8.5)
        ax_bar.set_title("Session Recommendation Comparison (Test Set)", fontsize=10.5)
        ax_bar.set_ylim(0, max(recalls + [0.1]) * 1.18)
        ax_bar.legend(fontsize=8.5)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.35)

    history = gru.get("history", [])
    if history:
        ax_gru = fig.add_axes([0.12, 0.08, 0.80, 0.19])
        epochs = [h["epoch"] for h in history]
        ax_gru.plot(epochs, [h["Recall@10"] for h in history], marker="o", label="Val Recall@10", color="#2563EB")
        ax_gru.plot(epochs, [h["MRR@10"] for h in history], marker="s", label="Val MRR@10", color="#F59E0B")
        ax_gru.set_title("GRU Validation Curves Across Epochs", fontsize=10.5)
        ax_gru.set_xlabel("Epoch", fontsize=9)
        ax_gru.legend(fontsize=8.5)
        ax_gru.grid(True, linestyle="--", alpha=0.35)
    elif tab_rows:
        ax_tab = fig.add_axes([0.08, 0.10, 0.84, 0.20])
        ax_tab.axis("off")
        cols = list(tab_rows[0].keys())
        ctext = [[f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]) for c in cols] for r in tab_rows]
        t2 = ax_tab.table(cellText=ctext, colLabels=cols, loc="center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(8.5)
        t2.scale(1, 1.45)

    pdf.savefig(fig)
    plt.close(fig)


def _render_findings_page(pdf: PdfPages, context: dict[str, Any]) -> None:
    comp = context.get("model_comparison", {})
    if not comp.get("observations") and not comp.get("limitations"):
        return

    fig = plt.figure(figsize=(8.27, 11.69))
    _add_page_header(fig, "Key Findings & Limitations", "Analytical Summary & Production Considerations")

    y = 0.84
    fig.text(0.06, y, "Key Findings", fontsize=12, fontweight="bold", color="#0F172A")
    y -= 0.032
    for obs in comp.get("observations", ["No evaluation findings available yet."]):
        wrapped = textwrap.wrap(obs, width=84)
        for idx, wrapped_line in enumerate(wrapped):
            prefix = "• " if idx == 0 else "  "
            fig.text(0.08, y, f"{prefix}{wrapped_line}", fontsize=10, color="#1E293B")
            y -= 0.024
        y -= 0.006

    y -= 0.025
    fig.text(0.06, y, "Limitations & Future Work", fontsize=12, fontweight="bold", color="#0F172A")
    y -= 0.032
    for lim in comp.get("limitations", ["No limitations documented yet."]):
        wrapped = textwrap.wrap(lim, width=84)
        for idx, wrapped_line in enumerate(wrapped):
            prefix = "• " if idx == 0 else "  "
            fig.text(0.08, y, f"{prefix}{wrapped_line}", fontsize=10, color="#334155")
            y -= 0.024
        y -= 0.006

    pdf.savefig(fig)
    plt.close(fig)


def generate_pdf_report(
    context: dict[str, Any] | None = None,
    output_path: Path | str | None = None,
    base_dir: Path | str = BASE_DIR,
) -> bytes:
    """Generate a multi-page PDF report and return its bytes."""
    ctx = context if context is not None else collect_report_context(base_dir)
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        _render_overview_page(pdf, ctx)
        _render_models_page(pdf, ctx)
        _render_findings_page(pdf, ctx)

    pdf_bytes = buffer.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)
    return pdf_bytes


if __name__ == "__main__":
    ctx = collect_report_context()
    out_pdf = BASE_DIR / "reports" / "yoochoose_full_report.pdf"
    pdf_data = generate_pdf_report(ctx, output_path=out_pdf)
    print(f"Generated PDF report ({len(pdf_data):,} bytes) -> {out_pdf}")