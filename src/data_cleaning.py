"""
data_cleaning.py - Unified data cleaning engine.

1. In-memory DataFrame cleaning and quality helpers.
2. Full source-file summary (dataset_info / describe style) and cleaning in chunks
   (CSV/TXT/TSV/DAT/Excel).
3. YooChoose-specific rules, applied only when dataset_type is clicks/buys/test.

The original source file is never modified.
"""

import os
import sqlite3
import tempfile
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from src.data_loader import YOOCHOOSE_COLUMNS, is_id_column, load_dataset_in_chunks

PLACEHOLDERS = {"", "?", "na", "n/a", "nan", "null", "none", "unknown", "-"}
UNDEFINED_LABEL = "undefined"   # YooChoose category 0 is labelled, not treated as missing
SAMPLE_LIMIT = 100_000       # max values kept per column for median / IQR / mode
SAMPLE_PER_CHUNK = 5_000     # random values taken from every chunk
LOG_KEYS = (
    "placeholder_values", "category_zero_replaced", "invalid_timestamps", "missing_id_rows",
    "missing_rule_rows", "invalid_numeric_values", "negative_numeric_values",
    "outliers_detected", "outlier_rows_removed",
)
TEXT_OPERATIONS = {
    "lowercase": lambda v: v.str.lower(),
    "uppercase": lambda v: v.str.upper(),
    "title": lambda v: v.str.title(),
    "remove_extra_spaces": lambda v: v.str.replace(r"\s+", " ", regex=True).str.strip(),
}


# ========================================================================
# Small shared helpers
# ========================================================================

def _is_text(series):
    return pdt.is_object_dtype(series) or pdt.is_string_dtype(series)


def _to_float(series):
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _parse_timestamp(series):
    return pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")


def _is_category_zero(name, dataset_type):
    """YooChoose: category 0 means 'unknown category' (labelled 'undefined')."""
    return dataset_type in ("clicks", "test") and str(name).lower() == "category"


def _category_zero_mask(series):
    """True where a category value is 0 (works for text and numeric columns)."""
    return series.astype("string").str.strip().eq("0").fillna(False).astype(bool)


def _placeholder_mask(series, placeholders=PLACEHOLDERS, zero_is_missing=False):
    values = series.astype("string").str.strip()
    mask = values.str.lower().isin(placeholders)
    if zero_is_missing:
        mask = mask | values.eq("0").fillna(False)
    return mask.fillna(False).astype(bool)


def _apply_text_operation(series, operation):
    values = series.astype("string")
    return TEXT_OPERATIONS.get(operation, lambda v: v)(values)


def _fill(series, value):
    """fillna that keeps numeric columns numeric."""
    if pdt.is_numeric_dtype(series):
        value = pd.to_numeric(value, errors="coerce")
        if pd.isna(value):
            return series
    return series.fillna(value)


def _replace_value(series, old, new):
    if pdt.is_numeric_dtype(series):
        old_n, new_n = pd.to_numeric(old, errors="coerce"), pd.to_numeric(new, errors="coerce")
        if pd.notna(old_n) and pd.notna(new_n):
            return series.mask(series == old_n, new_n)
    text = series.astype("string")
    return text.mask((text == str(old)).fillna(False), str(new))


def _convert(series, target):
    if target in ("numeric", "float"):
        return pd.to_numeric(series, errors="coerce")
    if target == "int":
        return pd.to_numeric(series, errors="coerce").astype("Int64")
    if target == "datetime":
        return pd.to_datetime(series, errors="coerce", utc=True)
    return series.astype(target)


def get_id_columns(df, extra_columns=None):
    detected = [c for c in df.columns if is_id_column(c)]
    extra = [c for c in (extra_columns or []) if c in df.columns]
    return list(dict.fromkeys(detected + extra))


def get_text_columns(df):
    return [c for c in df.columns if _is_text(df[c])]


def get_numeric_columns(df, dataset_type=None, threshold=0.95):
    """
    Numeric columns excluding IDs. For generic datasets, text columns whose
    non-placeholder values are >= threshold numeric are included too
    (e.g. a numeric column containing 'N/A').
    """
    columns = []
    for col in df.columns:
        series = df[col]
        if is_id_column(col) or pdt.is_bool_dtype(series) or pdt.is_datetime64_any_dtype(series):
            continue
        if pdt.is_numeric_dtype(series):
            columns.append(col)
        elif _is_text(series) and dataset_type not in YOOCHOOSE_COLUMNS:
            values = series.astype("string").str.strip()
            values = values[~values.str.lower().isin(PLACEHOLDERS)].dropna()
            if len(values) and pd.to_numeric(values, errors="coerce").notna().mean() >= threshold:
                columns.append(col)
    return columns


# ========================================================================
# 1. In-memory DataFrame cleaning
# ========================================================================

def clean_text_values(df, lowercase=False, exclude_columns=None):
    """Normalize text columns while preserving identifier columns."""
    result = df.copy(deep=True)
    protected = set(get_id_columns(result, exclude_columns))
    for col in get_text_columns(result):
        if col in protected:
            continue
        values = _apply_text_operation(result[col], "remove_extra_spaces")
        result[col] = values.str.lower() if lowercase else values
    return result


def replace_placeholders(df, columns=None):
    result = df.copy(deep=True)
    for col in (result.columns if columns is None else columns):
        if col in result.columns and _is_text(result[col]):
            values = result[col].astype("string").str.strip()
            result[col] = values.mask(_placeholder_mask(values), pd.NA)
    return result


def auto_convert_dtypes(df, exclude_columns=None, threshold=0.90):
    """Convert text columns only when >= threshold of non-missing values parse."""
    result = df.copy(deep=True)
    protected = set(get_id_columns(result, exclude_columns))

    for col in result.columns:
        if col in protected or not _is_text(result[col]):
            continue
        non_missing = result[col].dropna()
        if non_missing.empty:
            continue

        if pd.to_numeric(non_missing, errors="coerce").notna().mean() >= threshold:
            result[col] = pd.to_numeric(result[col], errors="coerce")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)   # format-inference notice
                parsed = pd.to_datetime(result[col], errors="coerce", utc=True)
            if parsed.loc[non_missing.index].notna().mean() >= threshold:
                result[col] = parsed
    return result


def detect_missing(df, dataset_type=None):
    """
    Missing cells per column, including placeholder text.
    YooChoose category 0 is NOT missing: it is labelled 'undefined' during cleaning.
    """
    def missing(col):
        series = df[col]
        placeholder = _placeholder_mask(series, PLACEHOLDERS) if _is_text(series) else False
        return int((series.isna() | placeholder).sum())

    counts = pd.Series({col: missing(col) for col in df.columns}, dtype="int64")
    report = pd.DataFrame({"missing": counts, "missing_%": (counts / max(len(df), 1) * 100).round(2)})
    return report[report["missing"] > 0].sort_values("missing", ascending=False)


def detect_duplicates(df, subset=None):
    return int(df.duplicated(subset=subset).sum())


def remove_duplicates(df, subset=None, keep="first"):
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def detect_invalid_values(df, extra_id_columns=None):
    rows, ids = [], set(get_id_columns(df, extra_id_columns))
    for col in df.columns:
        series = df[col]
        if _is_text(series):
            count = int(_placeholder_mask(series).sum())
            if count:
                rows.append((col, "Placeholder text", count))
        elif pdt.is_numeric_dtype(series):
            numeric = _to_float(series)
            infinite = int(np.isinf(numeric).sum())
            if infinite:
                rows.append((col, "Infinite values", infinite))
            negative = int((numeric < 0).sum()) if col not in ids else 0
            if negative:
                rows.append((col, "Negative values (review)", negative))
    return pd.DataFrame(rows, columns=["column", "issue", "count"])


def _outlier_mask(series, method="iqr", threshold=None):
    numeric = _to_float(series)
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(False, index=series.index), np.nan, np.nan

    if method == "iqr":
        factor = 1.5 if threshold is None else float(threshold)
        q1, q3 = valid.quantile([0.25, 0.75])
        lower, upper = q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
    elif method == "zscore":
        factor = 3.0 if threshold is None else float(threshold)
        mean, std = valid.mean(), valid.std()
        if pd.isna(std) or std == 0:
            return pd.Series(False, index=series.index), mean, mean
        lower, upper = mean - factor * std, mean + factor * std
    else:
        raise ValueError("Outlier method must be 'iqr' or 'zscore'.")

    return ((numeric < lower) | (numeric > upper)).fillna(False), lower, upper


def detect_outliers(df, columns=None, method="iqr", threshold=None, exclude_columns=None):
    protected = set(get_id_columns(df, exclude_columns))
    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    rows = []
    for col in columns:
        if col not in df.columns or col in protected or not pdt.is_numeric_dtype(df[col]):
            continue
        mask, lower, upper = _outlier_mask(df[col], method, threshold)
        rows.append((col, int(mask.sum()),
                     round(mask.sum() / max(df[col].notna().sum(), 1) * 100, 2), lower, upper))
    return pd.DataFrame(rows, columns=["column", "outliers", "outliers_%", "lower_bound", "upper_bound"])


def handle_missing(df, strategies=None, fill_value=None, constants=None,
                   protected_columns=None):
    """Apply selected strategies, never imputing detected or user-declared IDs."""
    result = df.copy(deep=True)
    protected = set(get_id_columns(result, protected_columns))

    for col, strategy in (strategies or {}).items():
        if col not in result.columns or col in protected or strategy in ("none", "keep"):
            continue
        if strategy == "drop_rows":
            result = result.loc[result[col].notna()].copy()
        elif strategy in ("mean", "median"):
            if pdt.is_numeric_dtype(result[col]):
                value = result[col].mean() if strategy == "mean" else result[col].median()
                result[col] = result[col].fillna(value)
        elif strategy == "mode":
            modes = result[col].mode(dropna=True)
            if not modes.empty:
                result[col] = _fill(result[col], modes.iloc[0])
        elif strategy == "constant":
            result[col] = _fill(result[col], (constants or {}).get(col, fill_value))
        else:
            raise ValueError(f"Unknown missing-value strategy: {strategy}")
    return result.reset_index(drop=True)


def handle_outliers(df, settings=None, protected_columns=None):
    """Apply explicitly selected outlier actions; identifier columns are excluded."""
    result = df.copy(deep=True)
    protected = set(get_id_columns(result, protected_columns))
    remove_mask = pd.Series(False, index=result.index)

    for col, config in (settings or {}).items():
        if col not in result.columns or col in protected or not pdt.is_numeric_dtype(result[col]):
            continue
        method, action = config.get("method", "none"), config.get("action", "clip")
        if method == "none":
            continue
        mask, lower, upper = _outlier_mask(result[col], method, config.get("threshold"))
        if pd.isna(lower) or pd.isna(upper):
            continue
        if action == "clip":
            result[col] = result[col].clip(lower, upper)
        elif action == "remove":
            remove_mask |= mask
        else:
            raise ValueError("Outlier action must be 'clip' or 'remove'.")

    return result.loc[~remove_mask].reset_index(drop=True)


def clean_dataset(df, options=None):
    """
    Reusable in-memory pipeline. options:
      clean_text, lowercase, replace_placeholders, auto_convert, remove_duplicates,
      missing_strategies, missing_constants, outlier_settings, drop_columns, dataset_type.
    Returns (cleaned_df, log_lines).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_dataset expects a pandas DataFrame.")

    settings = {
        "clean_text": True, "lowercase": False, "replace_placeholders": True,
        "auto_convert": True, "remove_duplicates": True, "missing_strategies": {},
        "missing_constants": {}, "outlier_settings": {}, "drop_columns": [],
        "dataset_type": None, "id_columns": [],
    }
    settings.update(options or {})
    dataset_type = settings["dataset_type"]

    original_rows, result, log = len(df), df.copy(deep=True), []
    ids = get_id_columns(result, settings.get("id_columns"))

    if settings["clean_text"]:
        result = clean_text_values(result, settings["lowercase"], exclude_columns=ids)
        log.append("Trimmed and normalized text values.")

    if settings["replace_placeholders"]:
        before = int(result.isna().sum().sum())
        result = replace_placeholders(result)
        log.append(f"Converted {int(result.isna().sum().sum()) - before:,} placeholder values to missing.")

    # YooChoose rule: category 0 is labelled 'undefined' (it is NOT treated as missing).
    keep_as_text = []
    if "category" in result.columns and _is_category_zero("category", dataset_type):
        zero = _category_zero_mask(result["category"])
        result["category"] = result["category"].astype("string")
        result.loc[zero, "category"] = UNDEFINED_LABEL
        keep_as_text = ["category"]      # stops auto-convert from turning 'undefined' back into NaN
        log.append(f"YooChoose rule: labelled {int(zero.sum()):,} category 0 values as '{UNDEFINED_LABEL}'.")

    if settings["auto_convert"]:
        result = auto_convert_dtypes(result, exclude_columns=ids + keep_as_text)
        log.append("Automatically converted suitable data types (IDs protected).")

    if dataset_type in YOOCHOOSE_COLUMNS and "timestamp" in result.columns:
        before_invalid = int(result["timestamp"].isna().sum())
        result["timestamp"] = _parse_timestamp(result["timestamp"])
        new_invalid = int(result["timestamp"].isna().sum()) - before_invalid
        log.append(f"Validated timestamp column; {max(new_invalid, 0):,} new invalid values detected.")

    if settings["remove_duplicates"]:
        duplicates = detect_duplicates(result)
        result = remove_duplicates(result)
        log.append(f"Removed {duplicates:,} exact duplicate rows.")

    before = len(result)
    result = handle_missing(result, settings["missing_strategies"], constants=settings["missing_constants"])
    if settings["missing_strategies"]:
        log.append(f"Applied missing-value strategies. Rows removed: {before - len(result):,}.")

    before = len(result)
    if dataset_type in YOOCHOOSE_COLUMNS:
        # YooChoose outliers are reported, never modified or removed.
        outlier_report = detect_outliers(
            result,
            columns=list(settings["outlier_settings"]),
            exclude_columns=ids,
        ) if settings["outlier_settings"] else pd.DataFrame()
        count = int(outlier_report["outliers"].sum()) if not outlier_report.empty else 0
        log.append(f"YooChoose outliers detected (values preserved): {count:,}.")
    else:
        result = handle_outliers(
            result, settings["outlier_settings"], protected_columns=ids
        )
        if settings["outlier_settings"]:
            log.append(f"Applied selected outlier rules. Rows removed: {before - len(result):,}.")

    # Keep the full event schema for session-based YooChoose modeling.
    requested_drop = settings["drop_columns"]
    drop = [] if dataset_type in YOOCHOOSE_COLUMNS else [c for c in requested_drop if c in result.columns]
    if drop:
        result = result.drop(columns=drop)
        log.append(f"Dropped columns: {', '.join(map(str, drop))}.")

    log.append(f"Finished: {original_rows:,} rows before, {len(result):,} after, "
               f"{original_rows - len(result):,} removed.")
    return result, log


# Backward-compatible helper names used by existing project code.
def clean_categorical(df, columns=None, lower=False):
    return clean_text_values(df, lowercase=lower)


def replace_invalid_with_nan(df, columns=None):
    return replace_placeholders(df, columns=columns)


def convert_dtypes(df, mapping):
    result = df.copy(deep=True)
    for col, target in (mapping or {}).items():
        if col in result.columns:
            result[col] = _convert(result[col], target)
    return result


def detect_yoochoose_issues(df, dataset_type=None):
    columns = ["column", "issue", "count"]
    if dataset_type not in YOOCHOOSE_COLUMNS:
        return pd.DataFrame(columns=columns)

    rows = []
    if "timestamp" in df.columns:
        rows.append(("timestamp", "Missing or invalid timestamps", int(_parse_timestamp(df["timestamp"]).isna().sum())))
    for col in ("session_id", "item_id"):
        if col in df.columns:
            rows.append((col, "Missing identifiers", int(df[col].isna().sum())))
    if "category" in df.columns and _is_category_zero("category", dataset_type):
        rows.append(("category", f"Category 0 (labelled '{UNDEFINED_LABEL}' in cleaning)",
                     int(_category_zero_mask(df["category"]).sum())))
    if dataset_type == "buys":
        for col in ("price", "quantity"):
            if col in df.columns:
                rows.append((col, f"Negative {col} (review)", int((_to_float(df[col]) < 0).sum())))
    return pd.DataFrame([r for r in rows if r[2]], columns=columns)


# ========================================================================
# 2. Full dataset / chunk-based processing
# ========================================================================

def _chunks(path, dataset_type, chunksize, extra_id_columns=None, **read_kwargs):
    """Yield raw chunks; preserve declared generic IDs as strings while reading."""
    yoochoose = dataset_type in YOOCHOOSE_COLUMNS
    options = {"dtype": "string"} if yoochoose else {"low_memory": False}
    options.update(on_bad_lines="warn", **read_kwargs)

    if not yoochoose and extra_id_columns:
        current_dtype = options.get("dtype")
        dtype_map = dict(current_dtype) if isinstance(current_dtype, dict) else {}
        for column in extra_id_columns:
            dtype_map[column] = "string"
        options["dtype"] = dtype_map

    yield from load_dataset_in_chunks(
        path, chunksize, dataset_type if yoochoose else None, raw=True, **options
    )


def _check_source(source_path, chunksize):
    source_path = Path(source_path)
    if not source_path.exists():
        raise FileNotFoundError(f"Dataset not found: {source_path}")
    if chunksize <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    return source_path


class _DuplicateTracker:
    """Disk-backed, batch-based duplicate tracking across chunks."""

    def __init__(self, folder=None):
        fd, name = tempfile.mkstemp(suffix=".sqlite", prefix="dedup_", dir=folder)
        os.close(fd)
        self.path = Path(name)
        self.conn = sqlite3.connect(str(self.path))

        # Disposable database: keep cache bounded and reduce sync overhead.
        for pragma in ("journal_mode = WAL", "synchronous = NORMAL", "temp_store = FILE",
                       "cache_size = -32000"):          # cache ~32 MB
            self.conn.execute(f"PRAGMA {pragma}")
        self.conn.execute("CREATE TABLE seen (h INTEGER PRIMARY KEY) WITHOUT ROWID")
        self.conn.execute("CREATE TEMP TABLE batch (h INTEGER PRIMARY KEY, first_pos INTEGER) WITHOUT ROWID")

    def keep_mask(self, frame):
        """Keep the first occurrence of each row hash, within and across chunks."""
        if frame.empty:
            return np.zeros(0, dtype=bool)

        hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy().view("int64")
        self.conn.execute("DELETE FROM batch")

        # Stage this chunk in one batch; repeated hashes keep their first position.
        self.conn.executemany("INSERT OR IGNORE INTO batch (h, first_pos) VALUES (?, ?)",
                              ((int(value), pos) for pos, value in enumerate(hashes)))

        # Only hashes not seen in earlier chunks are retained.
        new_positions = self.conn.execute(
            "SELECT batch.first_pos FROM batch LEFT JOIN seen ON seen.h = batch.h WHERE seen.h IS NULL"
        ).fetchall()

        self.conn.execute("INSERT OR IGNORE INTO seen (h) SELECT h FROM batch")
        self.conn.commit()

        keep = np.zeros(len(hashes), dtype=bool)
        if new_positions:
            keep[[row[0] for row in new_positions]] = True
        return keep

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # Close before unlinking: Windows keeps SQLite files locked otherwise.
        self.conn.close()
        try:
            self.path.unlink(missing_ok=True)
        except PermissionError:
            pass


def analyze_full_dataset(source_path, dataset_type="generic", chunksize=100_000,
                         progress_callback=None, extra_id_columns=None, **read_kwargs):
    """
    Scan the complete source in chunks and build a dataset_info / describe-style summary:
    rows, dtypes, missing, placeholders, invalid values, duplicates.
    """
    source_path = _check_source(source_path, chunksize)
    totals = {"total_rows": 0, "chunks_processed": 0, "duplicate_rows": 0}
    columns, invalid = {}, {}

    with _DuplicateTracker() as dup:
        for chunk in _chunks(
            source_path, dataset_type, chunksize,
            extra_id_columns=extra_id_columns, **read_kwargs
        ):
            totals["chunks_processed"] += 1
            totals["total_rows"] += len(chunk)

            for col in chunk.columns:
                series = chunk[col]
                entry = columns.setdefault(col, {"missing": 0, "placeholders": 0, "dtype": str(series.dtype)})
                missing = series.isna()
                entry["missing"] += int(missing.sum())
                if _is_text(series):
                    placeholder = _placeholder_mask(series, PLACEHOLDERS)
                    entry["placeholders"] += int((placeholder & ~missing).sum())

                # YooChoose category 0 is reported separately (it is not missing).
                if _is_category_zero(col, dataset_type):
                    zero_count = int(_category_zero_mask(series).sum())
                    if zero_count:
                        key = (col, f"Category 0 (labelled '{UNDEFINED_LABEL}' in cleaning)")
                        invalid[key] = invalid.get(key, 0) + zero_count

            for _, row in detect_invalid_values(chunk, extra_id_columns).iterrows():
                key = (row["column"], row["issue"])
                invalid[key] = invalid.get(key, 0) + int(row["count"])

            totals["duplicate_rows"] += int((~dup.keep_mask(chunk)).sum())

            if progress_callback:
                progress_callback({"chunks_processed": totals["chunks_processed"],
                                   "rows_scanned": totals["total_rows"]})

    rows = [{
        "column": col,
        "dtype": v["dtype"],
        "missing": v["missing"] + v["placeholders"],
        "missing_%": round((v["missing"] + v["placeholders"]) / max(totals["total_rows"], 1) * 100, 2),
        "placeholder_values": v["placeholders"],
    } for col, v in columns.items()]
    report = pd.DataFrame(rows, columns=["column", "dtype", "missing", "missing_%", "placeholder_values"])
    if not report.empty:
        report = report.sort_values(["missing", "column"], ascending=[False, True]).reset_index(drop=True)

    return {
        **totals,
        "column_report": report,
        "invalid_report": pd.DataFrame([(c, i, n) for (c, i), n in invalid.items()],
                                       columns=["column", "issue", "count"]),
        "source_file": source_path.name,
    }


def _collect_global_stats(source_path, dataset_type, chunksize, missing_rules, options):
    """
    One extra streaming pass for statistics needed before cleaning:
    mean (exact), median / mode / IQR limits (from a bounded random sample).
    """
    rules, outlier_cols = missing_rules or {}, options.get("outliers", {})
    protected = set(options.get("id_columns", []))
    needed = ({c for c, r in rules.items() if r in ("mean", "median", "mode")}
              | set(outlier_cols)) - protected
    stats = {"impute_values": {}, "outlier_bounds": {}}
    if not needed:
        return stats

    samples, sums, counts = {}, {}, {}
    for chunk in _chunks(
        source_path, dataset_type, chunksize,
        extra_id_columns=options.get("id_columns"),
    ):
        for col in needed & set(chunk.columns):
            values = chunk[col]
            if rules.get(col) != "mode" or col in outlier_cols:
                values = _to_float(values)
            values = values.dropna()
            if values.empty:
                continue
            if pdt.is_numeric_dtype(values):
                sums[col] = sums.get(col, 0.0) + float(values.sum())
                counts[col] = counts.get(col, 0) + len(values)
            samples.setdefault(col, []).append(values.sample(min(len(values), SAMPLE_PER_CHUNK), random_state=0))

    for col, parts in samples.items():
        sample = pd.concat(parts, ignore_index=True)
        if len(sample) > SAMPLE_LIMIT:
            sample = sample.sample(SAMPLE_LIMIT, random_state=0)
        rule = rules.get(col)
        if rule == "mean" and counts.get(col):
            stats["impute_values"][col] = sums[col] / counts[col]
        elif rule == "median":
            stats["impute_values"][col] = float(_to_float(sample).median())
        elif rule == "mode":
            modes = sample.mode()
            if not modes.empty:
                stats["impute_values"][col] = modes.iloc[0]
        if col in outlier_cols and len(sample) >= 4:
            q1, q3 = _to_float(sample).dropna().quantile([0.25, 0.75])
            factor = float(outlier_cols[col].get("factor", 1.5))
            stats["outlier_bounds"][col] = (float(q1 - factor * (q3 - q1)), float(q3 + factor * (q3 - q1)))
    return stats


def _clean_chunk(frame, dataset_type, missing_rules, options=None, stats=None):
    """
    Apply the selected operations to one chunk.
    Order: placeholders / category 0 -> YooChoose typing -> text -> replacements -> conversions
           -> invalid ranges -> missing values -> outliers -> YooChoose required fields.
    """
    options, stats = options or {}, stats or {}
    result, log = frame.copy(), dict.fromkeys(LOG_KEYS, 0)
    ids = set(get_id_columns(result, options.get("id_columns")))
    yoochoose = dataset_type in YOOCHOOSE_COLUMNS

    # 1. Trim text and normalise placeholders in the selected columns.
    #    YooChoose category 0 is labelled 'undefined' (not treated as missing).
    selected = set(options.get("placeholder_columns", result.columns))
    placeholders = set(options.get("placeholder_values", PLACEHOLDERS))
    for col in get_text_columns(result):
        raw_values = result[col].astype("string")
    values = raw_values if col in ids else raw_values.str.strip()

    mask = _placeholder_mask(
        values,
        placeholders if col in selected else set()
    )

    log["placeholder_values"] += int(mask.sum())
    result[col] = values.mask(mask, pd.NA)


    # YooChoose category 0 handling (works for numeric and text columns)
    if "category" in result.columns and _is_category_zero("category", dataset_type):
        zero = _category_zero_mask(result["category"])

    result["category"] = result["category"].astype("string")
    result.loc[zero, "category"] = UNDEFINED_LABEL

    log["category_zero_replaced"] += int(zero.sum())

    # 2. YooChoose typing (timestamp + purchase attributes).
    if yoochoose and "timestamp" in result.columns:
        result["timestamp"] = _parse_timestamp(result["timestamp"])
        log["invalid_timestamps"] += int(result["timestamp"].isna().sum())
    if dataset_type == "buys":
        for col in ("price", "quantity"):
            if col in result.columns:
                converted = pd.to_numeric(result[col], errors="coerce")
                log["invalid_numeric_values"] += int((result[col].notna() & converted.isna()).sum())
                log["negative_numeric_values"] += int((converted < 0).sum())
                result[col] = converted

    # 3. User-selected text standardisation, replacements and type conversions.
    for col, operation in options.get("text", {}).items():
        if col in result.columns and col not in ids and _is_text(result[col]):
            result[col] = _apply_text_operation(result[col], operation)
    for col, rule in options.get("replacements", {}).items():
        if col in result.columns and col not in ids and rule.get("old") is not None:
            result[col] = _replace_value(result[col], rule["old"], rule.get("new", ""))
    for col, target in options.get("conversions", {}).items():
        if col in result.columns and col not in ids:
            result[col] = _convert(result[col], target)

    # 4. Values outside the allowed numeric range become missing.
    for col, bounds in options.get("invalid_numeric", {}).items():
        if col in result.columns and col not in ids:
            numeric = _to_float(result[col])
            bad = numeric.notna() & (~np.isfinite(numeric) | (numeric < bounds["min"]) | (numeric > bounds["max"]))
            log["invalid_numeric_values"] += int(bad.sum())
            result[col] = numeric.mask(bad)

    # 5. Missing-value strategies chosen per column.
    constants = options.get("missing_constants", {})
    for col, rule in (missing_rules or {}).items():
        # IDs are protected. The category column of clicks/test is never imputed:
        # category 0 is already labelled 'undefined' and the rest stays as-is.
        if (
            col not in result.columns
            or col in ids
            or (dataset_type in ("clicks", "test") and col == "category")
            or rule == "keep"
        ):
            continue
        if rule == "drop_rows":
            before = len(result)
            result = result.loc[result[col].notna()].copy()
            log["missing_rule_rows"] += before - len(result)
        elif rule in ("mean", "median", "mode"):
            value = stats.get("impute_values", {}).get(col)
            if value is not None:
                if rule != "mode":
                    result[col] = pd.to_numeric(result[col], errors="coerce")
                result[col] = _fill(result[col], value)
        elif rule == "constant":
            result[col] = _fill(result[col], constants.get(col, "Unknown"))

    # 6. Outliers: generic datasets may apply the selected action; YooChoose is report-only.
    for col, config in options.get("outliers", {}).items():
        bounds = stats.get("outlier_bounds", {}).get(col)
        if col not in result.columns or col in ids or not bounds:
            continue
        numeric = _to_float(result[col])
        mask = numeric.notna() & ((numeric < bounds[0]) | (numeric > bounds[1]))
        log["outliers_detected"] += int(mask.sum())

        if yoochoose:
            continue

        action = config.get("action", "keep")
        if action == "clip":
            result[col] = numeric.clip(*bounds)
        elif action in ("drop_rows", "remove"):
            result = result.loc[~mask].copy()
            log["outlier_rows_removed"] += int(mask.sum())
        elif action == "keep":
            pass
        else:
            raise ValueError(f"Unknown outlier action for {col}: {action}")

    # 7. YooChoose events without IDs or a valid timestamp are unusable for sessions.
    if yoochoose:
        required = [c for c in ("session_id", "item_id") if c in result.columns]
        if required:
            bad = result[required].isna().any(axis=1)
            log["missing_id_rows"] += int(bad.sum())
            result = result.loc[~bad].copy()
        if "timestamp" in result.columns:
            result = result.loc[result["timestamp"].notna()].copy()

    return result, log


_REPORT_FIELDS = (
    ("Chunks processed", "chunks_processed"),
    ("Exact duplicates removed", "duplicates_removed"),
    ("Placeholder values normalized", "placeholder_values"),
    (f"Category 0 values labelled '{UNDEFINED_LABEL}'", "category_zero_replaced"),
    ("Invalid timestamps detected", "invalid_timestamps"),
    ("Rows removed for missing IDs", "missing_id_rows"),
    ("Rows removed by selected missing rules", "missing_rule_rows"),
    ("Invalid numeric values", "invalid_numeric_values"),
    ("Negative numeric values (reported only)", "negative_numeric_values"),
    ("Outliers detected (IQR)", "outliers_detected"),
    ("Rows removed as outliers", "outlier_rows_removed"),
)


def _report_lines(stats, output_path, drop_columns):
    return [
        "FULL DATASET CLEANING REPORT", "=" * 32,
        f"Source: {stats['source_file']}",
        f"Output: {Path(output_path).name}",
        f"Rows before: {stats['input_rows']:,}",
        f"Rows after: {stats['output_rows']:,}",
        f"Rows removed overall: {stats['input_rows'] - stats['output_rows']:,}",
        *(f"{label}: {stats[key]:,}" for label, key in _REPORT_FIELDS),
        f"Dropped columns: {', '.join(map(str, drop_columns)) or 'none'}",
        "",
        "The original source file was not modified.",
    ]


def clean_full_dataset(source_path, dataset_type="generic", output_path=None, chunksize=100_000,
                       remove_duplicates=True, missing_rules=None, progress_callback=None,
                       cleaning_options=None):
    """Clean the complete source file chunk by chunk and write a CSV + a text report."""
    source_path = _check_source(source_path, chunksize)
    output_path = (Path(output_path) if output_path
                   else source_path.parent.parent / "processed" / f"{source_path.stem}-cleaned.csv")
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_path.with_name(output_path.stem + "-report.txt")

    options = dict(cleaning_options or {})
    options.setdefault("id_columns", [])
    # Preserve the complete YooChoose event schema for downstream session-based modeling.
    # Generic datasets may still use the user-selected drop-columns option.
    drop_columns = [] if dataset_type in YOOCHOOSE_COLUMNS else list(options.get("drop_columns", []))
    global_stats = _collect_global_stats(source_path, dataset_type, chunksize, missing_rules, options)

    stats = dict.fromkeys(("input_rows", "output_rows", "chunks_processed", "duplicates_removed", *LOG_KEYS), 0)
    stats["source_file"] = source_path.name

    fd, temp_name = tempfile.mkstemp(suffix=".csv", prefix="clean_", dir=output_dir)
    os.close(fd)
    temp_path, wrote_header = Path(temp_name), False

    try:
        with (_DuplicateTracker(output_dir) if remove_duplicates else nullcontext()) as dup:
            for chunk in _chunks(
                source_path, dataset_type, chunksize,
                extra_id_columns=options.get("id_columns"),
            ):
                stats["chunks_processed"] += 1
                stats["input_rows"] += len(chunk)

                cleaned, log = _clean_chunk(chunk, dataset_type, missing_rules, options, global_stats)
                for key, value in log.items():
                    stats[key] += value

                if dup is not None and not cleaned.empty:
                    keep = dup.keep_mask(cleaned)
                    stats["duplicates_removed"] += int((~keep).sum())
                    cleaned = cleaned.loc[keep]

                # Columns are dropped after de-duplication so duplicates refer to full rows.
                cleaned = cleaned.drop(columns=[c for c in drop_columns if c in cleaned.columns])
                cleaned.to_csv(temp_path, mode="a", index=False, header=not wrote_header, encoding="utf-8")
                wrote_header = True
                stats["output_rows"] += len(cleaned)

                if progress_callback:
                    progress_callback(stats.copy())

        temp_path.replace(output_path)
        report_path.write_text("\n".join(_report_lines(stats, output_path, drop_columns)), encoding="utf-8")
        stats["output_path"], stats["report_path"] = str(output_path), str(report_path)
        return stats
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
