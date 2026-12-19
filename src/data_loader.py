"""data_loader.py - Generic dataset loading, YooChoose loading, overview helpers and export."""

import codecs
import csv
import io
from pathlib import Path

import pandas as pd

# ========================= Settings =========================

CHUNK_SIZE = 100_000
PREVIEW_ROWS = 1_000

SUPPORTED_FORMATS = (".csv", ".dat", ".txt", ".tsv", ".xlsx", ".xls")
EXCEL_FORMATS = (".xlsx", ".xls")

CLICKS_COLUMNS = ["session_id", "timestamp", "item_id", "category"]
BUYS_COLUMNS = ["session_id", "timestamp", "item_id", "price", "quantity"]
YOOCHOOSE_COLUMNS = {"clicks": CLICKS_COLUMNS, "buys": BUYS_COLUMNS, "test": CLICKS_COLUMNS}

ID_NAMES = {"id", "session_id", "item_id"}


def is_id_column(name):
    """True for identifier columns (id, *_id). They are never auto-converted."""
    name = str(name).strip().lower()
    return name in ID_NAMES or name.endswith("_id")


# ========================= File Helpers =========================

def prepare_file(file):
    if hasattr(file, "seek"):
        file.seek(0)


def _name(file):
    return str(getattr(file, "name", file)).lower()


def _read_sample(file, size=10_000):
    """Return the first `size` bytes of a path or file-like object."""
    if isinstance(file, (str, Path)):
        with open(file, "rb") as handle:
            return handle.read(size)
    prepare_file(file)
    sample = file.read(size)
    prepare_file(file)
    return sample if isinstance(sample, bytes) else sample.encode("utf-8")


def get_separator(file):
    if _name(file).endswith(".tsv"):
        return "\t"
    try:
        sample = _read_sample(file, 5_000).decode("utf-8-sig", errors="replace")
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except Exception:
        return ","


def get_encoding(file):
    # Incremental decoder: a multi-byte character cut at the end of the
    # sample is not mistaken for a real decoding error.
    try:
        codecs.getincrementaldecoder("utf-8-sig")().decode(_read_sample(file), final=False)
        return "utf-8-sig"
    except UnicodeDecodeError:
        return "latin-1"


# ========================= YooChoose Helpers =========================

def _get_yoochoose_columns(dataset_type):
    if dataset_type not in YOOCHOOSE_COLUMNS:
        raise ValueError("Unknown YooChoose dataset type.")
    return YOOCHOOSE_COLUMNS[dataset_type]


def _prepare_yoochoose_chunk(chunk, dataset_type):
    chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="coerce", utc=True, format="ISO8601")
    if "category" in chunk.columns:
        chunk["category"] = chunk["category"].astype("string")
    if dataset_type == "buys":
        for col in ("price", "quantity"):
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
    return chunk



def _csv_options(file, dataset_type, kwargs):
    """Shared read_csv options for normal and chunked loading."""
    options = dict(kwargs)

    if dataset_type:
        options.setdefault("header", None)
        options.setdefault("names", _get_yoochoose_columns(dataset_type))
        options.setdefault("sep", ",")
        options.setdefault("dtype", "string")

    options["sep"] = options.get("sep") or get_separator(file)
    options["encoding"] = options.get("encoding") or get_encoding(file)

    return options


# ========================= Normal Loading =========================

def load_dataset(file, nrows=None, dataset_type=None, **kwargs):
    if not _name(file).endswith(SUPPORTED_FORMATS):
        raise ValueError("Unsupported file format.")

    if _name(file).endswith(EXCEL_FORMATS):
        prepare_file(file)
        return pd.read_excel(file, nrows=nrows, **kwargs)

    options = _csv_options(file, dataset_type, kwargs)
    prepare_file(file)
    df = pd.read_csv(file, nrows=nrows, **options)
    return _prepare_yoochoose_chunk(df, dataset_type) if dataset_type else df


def load_clicks(file_path):
    return load_dataset(file_path, dataset_type="clicks")


def load_buys(file_path):
    return load_dataset(file_path, dataset_type="buys")


def load_test(file_path):
    return load_dataset(file_path, dataset_type="test")


def load_all_data(data_folder):
    """Load all YooChoose files into memory. Use only for small datasets."""
    folder = Path(data_folder)
    return {kind: load_dataset(folder / f"yoochoose-{kind}.dat", dataset_type=kind)
            for kind in ("clicks", "buys", "test")}


# ========================= Chunk Loading =========================

def load_dataset_in_chunks(file_path, chunksize=CHUNK_SIZE, dataset_type=None, raw=False, **kwargs):
    """
    Yield DataFrames of `chunksize` rows.
    raw=True skips the YooChoose type parsing (values stay as read).
    Excel files cannot be streamed: they are read fully, then sliced.
    """
    if chunksize <= 0:
        raise ValueError("chunksize must be greater than zero.")

    if _name(file_path).endswith(EXCEL_FORMATS):
        frame = pd.read_excel(file_path)
        for start in range(0, len(frame), chunksize):
            yield frame.iloc[start:start + chunksize].copy()
        return

    options = _csv_options(file_path, dataset_type, kwargs)
    prepare_file(file_path)
    for chunk in pd.read_csv(file_path, chunksize=chunksize, **options):
        yield _prepare_yoochoose_chunk(chunk, dataset_type) if dataset_type and not raw else chunk


def process_dataset_in_chunks(file_path, output_path, chunksize=CHUNK_SIZE, dataset_type=None, **read_kwargs):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)

    total_rows = total_chunks = 0
    for chunk in load_dataset_in_chunks(file_path, chunksize, dataset_type, **read_kwargs):
        chunk.to_csv(output_path, mode="a", header=(total_chunks == 0), index=False)
        total_rows += len(chunk)
        total_chunks += 1

    return {"rows_processed": total_rows, "chunks_processed": total_chunks, "output_path": str(output_path)}


# ========================= Dataset Overview =========================

def keep_original_copy(df):
    return df.copy(deep=True)


def get_column_types(df):
    ids = [c for c in df.columns if is_id_column(c)]
    datetime = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    numerical = [c for c in df.select_dtypes(include="number").columns if c not in ids]
    categorical = [c for c in df.columns if c not in ids + numerical + datetime]
    return {"numerical": numerical, "categorical": categorical, "datetime": datetime, "id": ids}


def get_overview(df):
    types = get_column_types(df)
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
        "numerical_columns": len(types["numerical"]),
        "categorical_columns": len(types["categorical"]),
        "datetime_columns": len(types["datetime"]),
    }


def get_column_info(df):
    return pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "non_null": df.notna().sum().values,
        "missing": df.isna().sum().values,
        "unique": df.nunique().values,
    })


def get_head_tail(df, n=5):
    return df.head(n), df.tail(n)


def get_descriptive_stats(df):
    types = get_column_types(df)
    describe = lambda cols: df[cols].describe().T if cols else pd.DataFrame()
    return describe(types["numerical"]), describe(types["categorical"])


# ========================= Export =========================

def export_dataframe(df, file_format="csv"):
    result = df.copy()
    for col in result.select_dtypes(include=["datetimetz"]).columns:
        result[col] = result[col].dt.tz_localize(None)

    if file_format == "csv":
        return result.to_csv(index=False).encode("utf-8")
    if file_format == "excel":
        buffer = io.BytesIO()
        result.to_excel(buffer, index=False)
        return buffer.getvalue()
    raise ValueError("Format must be csv or excel.")


def save_processed(df, name="cleaned_data.csv", folder="data/processed"):
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    file_path = path / name
    df.to_csv(file_path, index=False)
    return str(file_path)