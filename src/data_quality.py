"""Data quality assessment, reports, and before/after comparison.

Full-file scanning is delegated to src.data_cleaning.analyze_full_dataset.
This module reports results only; it does not modify dataset values.
"""
from pathlib import Path
import pandas as pd

from src.data_cleaning import (
    analyze_full_dataset,
    detect_duplicates,
    detect_invalid_values,
    detect_missing,
    detect_outliers,
    get_id_columns,
)


def _empty_report(columns):
    return pd.DataFrame(columns=columns)


def _count_column(report, column):
    if report is None or report.empty or column not in report.columns:
        return 0
    return int(pd.to_numeric(report[column], errors="coerce").fillna(0).sum())


def _safe_missing(df, dataset_type=None):
    report = detect_missing(df, dataset_type=dataset_type)
    return _empty_report(["missing", "missing_%"]) if report is None else report


def _safe_invalid(df, extra_id_columns=None):
    report = detect_invalid_values(df, extra_id_columns=extra_id_columns)
    return _empty_report(["column", "issue", "count"]) if report is None else report


def _safe_outliers(df, extra_id_columns=None):
    protected = get_id_columns(df, extra_id_columns)
    report = detect_outliers(df, exclude_columns=protected)
    if report is None:
        return _empty_report(["column", "outliers", "outliers_%", "lower_bound", "upper_bound"])
    if not report.empty and "outliers" in report.columns:
        report = report.loc[report["outliers"] > 0].reset_index(drop=True)
    return report


def _constant_column_count(df):
    return sum(df[col].nunique(dropna=False) <= 1 for col in df.columns)


def _metrics(rows, columns, missing_cells, duplicates, invalid, constants=0):
    rows, columns, missing_cells, duplicates, invalid, constants = map(
        int, (rows, columns, missing_cells, duplicates, invalid, constants)
    )
    total_cells = rows * columns
    completeness = 100 * (1 - missing_cells / total_cells) if total_cells else 100
    uniqueness = 100 * (1 - duplicates / rows) if rows else 100
    return {
        "rows": rows,
        "columns": columns,
        "missing_cells": missing_cells,
        "missing_%": round(100 - completeness, 2),
        "duplicate_rows": duplicates,
        "duplicate_%": round(100 - uniqueness, 2),
        "constant_columns": constants,
        "invalid_values": invalid,
        # Custom score: completeness and uniqueness only.
        "quality_score": round((completeness + uniqueness) / 2, 2),
    }


def quality_metrics(df, dataset_type=None, extra_id_columns=None):
    """Calculate quality metrics for an in-memory DataFrame or preview."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("quality_metrics expects a pandas DataFrame.")
    missing = _safe_missing(df, dataset_type)
    invalid = _safe_invalid(df, extra_id_columns)
    return _metrics(
        rows=len(df),
        columns=len(df.columns),
        missing_cells=_count_column(missing, "missing"),
        duplicates=detect_duplicates(df),
        invalid=_count_column(invalid, "count"),
        constants=_constant_column_count(df),
    )


def _issues(metrics, invalid, outliers=None):
    issues = []
    if metrics["missing_cells"]:
        issues.append(f"{metrics['missing_cells']:,} missing cells.")
    if metrics["duplicate_rows"]:
        issues.append(f"{metrics['duplicate_rows']:,} duplicate rows.")
    if metrics["constant_columns"]:
        issues.append(f"{metrics['constant_columns']} constant columns.")
    if invalid is not None and not invalid.empty:
        for _, row in invalid.iterrows():
            issues.append(f"{row['column']}: {int(row['count']):,} {row['issue']}.")
    if outliers is not None and not outliers.empty:
        for _, row in outliers.iterrows():
            issues.append(f"{row['column']}: {int(row['outliers']):,} potential outliers.")
    return issues or ["No major quality issues detected."]


def generate_quality_report(df, dataset_type=None, extra_id_columns=None):
    """Generate a quality report for the supplied DataFrame (often a preview)."""
    metrics = quality_metrics(df, dataset_type, extra_id_columns)
    missing = _safe_missing(df, dataset_type)
    invalid = _safe_invalid(df, extra_id_columns)
    outliers = _safe_outliers(df, extra_id_columns)
    return {
        "metrics": metrics,
        "missing": missing,
        "invalid": invalid,
        "outliers": outliers,
        "issues": _issues(metrics, invalid, outliers),
        "notes": [
            "This report describes only the DataFrame supplied to the function.",
            "If the DataFrame is a preview, the metrics describe the preview only.",
            "Potential outliers are reported; this function does not modify data.",
            "Quality score uses completeness and uniqueness only.",
        ],
    }


def report_to_text(report):
    lines = ["# Data Quality Report", "", "## Summary"]
    lines.extend(f"- {key}: {value}" for key, value in report["metrics"].items())
    lines.extend(["", "## Issues"])
    lines.extend(f"- {issue}" for issue in report["issues"])
    for title, key in (("Missing Values", "missing"), ("Invalid Values", "invalid"), ("Outliers", "outliers")):
        table = report.get(key)
        if isinstance(table, pd.DataFrame) and not table.empty:
            lines.extend(["", f"## {title}", table.to_string(index=False)])
    lines.extend([
        "",
        "Note: Quality score is a custom metric based on completeness and uniqueness; "
        "it is not a universal data-quality standard.",
    ])
    if report.get("notes"):
        lines.extend(["", "## Notes"])
        lines.extend(f"- {note}" for note in report["notes"])
    return "\n".join(lines)


def export_quality_report(report, file_path):
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_to_text(report), encoding="utf-8")
    return f"Report exported to {path}"


def compare_metrics(before, after):
    result = pd.DataFrame({"before": before, "after": after})
    before_numeric = pd.to_numeric(result["before"], errors="coerce")
    after_numeric = pd.to_numeric(result["after"], errors="coerce")
    result["change"] = (after_numeric - before_numeric).round(2)
    return result


def compare_quality(before_df, after_df, dataset_type=None, extra_id_columns=None):
    before = quality_metrics(before_df, dataset_type, extra_id_columns)
    after = quality_metrics(after_df, dataset_type, extra_id_columns)
    return compare_metrics(before, after)


def report_from_profile(profile):
    """Convert the full-file scanner profile into the common report structure."""
    def frame(key, columns):
        value = profile.get(key)
        return value.copy() if isinstance(value, pd.DataFrame) else _empty_report(columns)

    columns = frame("column_report", ["column", "dtype", "missing", "missing_%", "placeholder_values"])
    invalid = frame("invalid_report", ["column", "issue", "count"])
    outliers = frame("outliers_report", ["column", "outliers", "outliers_%", "lower_bound", "upper_bound"])

    # The current analyzer returns one row per source column in column_report.
    total_columns = int(profile.get("total_columns", len(columns)))
    metrics = _metrics(
        rows=profile.get("total_rows", 0),
        columns=total_columns,
        missing_cells=_count_column(columns, "missing"),
        duplicates=profile.get("duplicate_rows", 0),
        invalid=_count_column(invalid, "count"),
        constants=profile.get("constant_columns", 0),
    )
    if not columns.empty and "column" in columns.columns:
        missing = columns.loc[
            pd.to_numeric(columns["missing"], errors="coerce").fillna(0) > 0
        ].set_index("column").copy()
    else:
        missing = _empty_report(["missing", "missing_%"])

    notes = [
        "The complete dataset was analyzed using chunk-based reading.",
        "Duplicate detection was performed across chunk boundaries.",
        "Missing-value totals are based on the full-file scan.",
    ]
    if "invalid_report" not in profile:
        notes.append("Invalid-value details are not available in this full-file profile.")
    if "outliers_report" not in profile:
        notes.append("Full-file outlier detection is not implemented by the current analyzer.")
    if profile.get("constant_columns") is None:
        notes.append("Full-file constant-column detection is not implemented by the current analyzer.")
    return {
        "metrics": metrics,
        "missing": missing,
        "invalid": invalid,
        "outliers": outliers,
        "issues": _issues(metrics, invalid, outliers),
        "notes": notes,
    }


def analyze_large_dataset_quality(
    file_path, chunksize=100_000, dataset_type=None, progress_callback=None,
    extra_id_columns=None, **read_kwargs
):
    """Run the cleaning engine's full-file chunk scanner and format its profile."""
    profile = analyze_full_dataset(
        source_path=file_path,
        dataset_type=dataset_type or "generic",
        chunksize=chunksize,
        progress_callback=progress_callback,
        extra_id_columns=extra_id_columns,
        **read_kwargs,
    )
    return report_from_profile(profile)
