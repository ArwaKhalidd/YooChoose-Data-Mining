
"""Data quality assessment and reports using standard Pandas operations."""

from pathlib import Path
from io import StringIO

import pandas as pd

from src.data_cleaning import (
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

    return int(
        pd.to_numeric(report[column], errors="coerce")
        .fillna(0)
        .sum()
    )


def _safe_missing(df, dataset_type=None):
    report = detect_missing(df, dataset_type=dataset_type)

    if report is None:
        return _empty_report(["missing", "missing_%"])

    return report


def _safe_invalid(df, extra_id_columns=None):
    report = detect_invalid_values(df, extra_id_columns=extra_id_columns)

    if report is None:
        return _empty_report(["column", "issue", "count"])

    return report


def _safe_outliers(df, extra_id_columns=None, dataset_type=None):
    protected = get_id_columns(df, extra_id_columns)

    # Category is categorical, not a numerical measurement
    if dataset_type in ("clicks", "test") and "category" in df.columns:
        protected.append("category")

    report = detect_outliers(df, exclude_columns=protected)

    if report is None:
        return _empty_report([
            "column",
            "outliers",
            "outliers_%",
            "lower_bound",
            "upper_bound",
        ])

    if not report.empty and "outliers" in report.columns:
        report = report.loc[report["outliers"] > 0].reset_index(drop=True)

    return report
def dataset_overview(df):
    """Display general dataset information using standard Pandas methods."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("dataset_overview expects a pandas DataFrame.")

    info_buffer = StringIO()
    df.info(buf=info_buffer)

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "data_types": df.dtypes.astype(str),
        "info": info_buffer.getvalue(),
        "description": df.describe(include="all"),
        "first_rows": df.head(),
        "last_rows": df.tail(),
    }


def _constant_column_count(df):
    return sum(
        df[col].nunique(dropna=False) <= 1
        for col in df.columns
    )


def _metrics(rows, columns, missing_cells, duplicates, invalid, constants=0):
    rows, columns, missing_cells, duplicates, invalid, constants = map(
        int,
        (rows, columns, missing_cells, duplicates, invalid, constants)
    )

    total_cells = rows * columns

    completeness = (
        100 * (1 - missing_cells / total_cells)
        if total_cells else 100
    )

    uniqueness = (
        100 * (1 - duplicates / rows)
        if rows else 100
    )

    return {
        "rows": rows,
        "columns": columns,
        "missing_cells": missing_cells,
        "missing_%": round(100 - completeness, 2),
        "duplicate_rows": duplicates,
        "duplicate_%": round(100 - uniqueness, 2),
        "constant_columns": constants,
        "invalid_values": invalid,
        "quality_score": round(
            (completeness + uniqueness) / 2, 2
        ),
    }


def quality_metrics(df, dataset_type=None, extra_id_columns=None):
    """Calculate quality metrics for a DataFrame."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("quality_metrics expects a pandas DataFrame.")

    missing = _safe_missing(df, dataset_type)
    invalid = _safe_invalid(df, extra_id_columns)

    return _metrics(
        rows=len(df),
        columns=len(df.columns),
        missing_cells=_count_column(missing, "missing"),
        duplicates=int(df.duplicated().sum()),
        invalid=_count_column(invalid, "count"),
        constants=_constant_column_count(df),
    )


def _issues(metrics, invalid, outliers=None):
    issues = []

    if metrics["missing_cells"]:
        issues.append(
            f"{metrics['missing_cells']:,} missing cells."
        )

    if metrics["duplicate_rows"]:
        issues.append(
            f"{metrics['duplicate_rows']:,} duplicate rows."
        )

    if metrics["constant_columns"]:
        issues.append(
            f"{metrics['constant_columns']} constant columns."
        )

    if invalid is not None and not invalid.empty:
        for _, row in invalid.iterrows():
            issues.append(
                f"{row['column']}: {int(row['count']):,} {row['issue']}."
            )

    if outliers is not None and not outliers.empty:
        for _, row in outliers.iterrows():
            issues.append(
                f"{row['column']}: {int(row['outliers']):,} potential outliers."
            )

    return issues or ["No major quality issues detected."]


def generate_quality_report(
    df,
    dataset_type=None,
    extra_id_columns=None
):
    """Generate a quality report for a DataFrame."""

    overview = dataset_overview(df)

    metrics = quality_metrics(
        df,
        dataset_type,
        extra_id_columns
    )

    missing = _safe_missing(df, dataset_type)
    invalid = _safe_invalid(df, extra_id_columns)
    outliers = _safe_outliers(df, extra_id_columns, dataset_type)
    return {
        "overview": overview,
        "metrics": metrics,
        "missing": missing,
        "invalid": invalid,
        "outliers": outliers,
        "issues": _issues(metrics, invalid, outliers),
        "notes": [
            "The report describes only the supplied DataFrame.",
            "No dataset values are modified.",
            "Outliers are potential values that need investigation.",
            "Quality score is based on completeness and uniqueness only.",
        ],
    }


def report_to_text(report):
    lines = ["# Data Quality Report"]

    overview = report["overview"]

    lines.extend([
        "",
        "## Dataset Overview",
        f"Shape: {overview['shape']}",
        "",
        "### Dataset Information",
        overview["info"],
        "",
        "### Descriptive Statistics",
        overview["description"].to_string(),
        "",
        "### First 5 Rows",
        overview["first_rows"].to_string(index=False),
        "",
        "### Last 5 Rows",
        overview["last_rows"].to_string(index=False),
        "",
        "## Quality Summary",
    ])

    lines.extend(
        f"- {key}: {value}"
        for key, value in report["metrics"].items()
    )

    lines.extend(["", "## Issues"])

    lines.extend(
        f"- {issue}"
        for issue in report["issues"]
    )

    for title, key in (
        ("Missing Values", "missing"),
        ("Invalid Values", "invalid"),
        ("Outliers", "outliers"),
    ):
        table = report.get(key)

        if isinstance(table, pd.DataFrame) and not table.empty:
            lines.extend([
                "",
                f"## {title}",
                table.to_string(index=False),
            ])

    if report.get("notes"):
        lines.extend(["", "## Notes"])
        lines.extend(
            f"- {note}"
            for note in report["notes"]
        )

    return "\n".join(lines)


def export_quality_report(report, file_path):
    path = Path(file_path)

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        report_to_text(report),
        encoding="utf-8"
    )

    return f"Report exported to {path}"


def compare_metrics(before, after):
    result = pd.DataFrame({
        "before": before,
        "after": after
    })

    before_numeric = pd.to_numeric(
        result["before"], errors="coerce"
    )

    after_numeric = pd.to_numeric(
        result["after"], errors="coerce"
    )

    result["change"] = (
        after_numeric - before_numeric
    ).round(2)

    return result


def compare_quality(
    before_df,
    after_df,
    dataset_type=None,
    extra_id_columns=None
):
    before = quality_metrics(
        before_df,
        dataset_type,
        extra_id_columns
    )

    after = quality_metrics(
        after_df,
        dataset_type,
        extra_id_columns
    )

    return compare_metrics(before, after)
