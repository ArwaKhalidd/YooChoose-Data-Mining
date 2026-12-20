"""Shared cached loaders, dynamic dataset discovery, and workspace adapters."""
from __future__ import annotations

import importlib.util
import json
import pickle
import re
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as pdt
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
SAMPLE_DIR = PROJECT_DIR / "data" / "sample"
UPLOAD_DIR = PROJECT_DIR / "data" / "raw" / "uploads"
SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".txt", ".dat", ".xlsx", ".xls"}
WORKSPACES_ROOT = PROCESSED_DIR / "workspaces"
SESSIONREC_SRC = PROJECT_DIR / "src"
SESSIONREC_TABLES = PROJECT_DIR / "outputs" / "eda" / "tables"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def load_sessionrec_module(module_name: str) -> ModuleType:
    """
    Load a module from root src directory
    without colliding with the root src package.
    """
    cache_key = f"_sessionrec_{module_name}"

    if cache_key in sys.modules:
        return sys.modules[cache_key]

    module_path = SESSIONREC_SRC / f"{module_name}.py"

    if not module_path.is_file():
        raise FileNotFoundError(
            f"Module not found: {module_path}\n"
            f"Available files: {[p.name for p in SESSIONREC_SRC.glob('*.py')]}"
        )

    spec = importlib.util.spec_from_file_location(cache_key, module_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {module_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[cache_key] = mod

    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(cache_key, None)
        raise

    return mod

def read_json_safe(path: Path) -> dict[str, Any]:
    if path.is_file():
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def slugify(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(name).stem).strip("_")
    return clean[:48] or "dataset"


def get_available_datasets() -> dict[str, dict[str, Any]]:
    """
    Discover datasets available across session state and processed files:
    cleaned upload/session dataset, explorer source, and default YooChoose samples.
    """
    options: dict[str, dict[str, Any]] = {}

    clean_res = st.session_state.get("dynamic_clean_result")
    if isinstance(clean_res, dict) and clean_res.get("output_path"):
        out_p = Path(clean_res["output_path"])
        if out_p.is_file():
            options[f"Cleaned Active Dataset ({out_p.name})"] = {
                "kind": "file",
                "path": out_p,
                "dataset_type": st.session_state.get("dataset_type", "generic"),
                "header": 0,
                "workspace": (
                    PROCESSED_DIR
                    if out_p.name == "clicks-sample-cleaned.csv"
                    else WORKSPACES_ROOT / slugify(out_p.name)
                ),
            }

    src_path_val = st.session_state.get("dataset_source_path")
    dtype = st.session_state.get("dataset_type", "generic")
    if src_path_val and Path(src_path_val).is_file():
        sp = Path(src_path_val)
        options[f"Explorer Source ({sp.name})"] = {
            "kind": "file",
            "path": sp,
            "dataset_type": None if dtype == "generic" else dtype,
            "header": "infer" if dtype == "generic" else None,
            "workspace": (
                PROCESSED_DIR
                if sp.stem.startswith("clicks-sample")
                else WORKSPACES_ROOT / slugify(sp.name)
            ),
        }

    preview_df = st.session_state.get("data")
    if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
        sname = st.session_state.get("dataset_source_name", "explorer_preview")
        options[f"In-Memory Explorer Preview ({sname})"] = {
            "kind": "dataframe",
            "df": preview_df,
            "dataset_type": dtype,
            "workspace": WORKSPACES_ROOT / slugify(str(sname)),
        }

    # Any previously uploaded file (generic datasets) stays available after switching.
    known_paths = {
        str(Path(e["path"]).resolve()) for e in options.values() if e.get("kind") == "file"
    }
    if UPLOAD_DIR.is_dir():
        for up in sorted(UPLOAD_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if up.suffix.lower() in SUPPORTED_EXTENSIONS and str(up.resolve()) not in known_paths:
                options[f"Uploaded File ({up.name})"] = {
                    "kind": "file",
                    "path": up,
                    "dataset_type": "generic",
                    "header": "infer",
                    "workspace": WORKSPACES_ROOT / slugify(up.name),
                }

    clicks_clean = PROCESSED_DIR / "clicks-sample-cleaned.csv"
    if clicks_clean.is_file():
        options["Built-in Sample: Clicks (clicks-sample-cleaned.csv)"] = {
            "kind": "file",
            "path": clicks_clean,
            "dataset_type": "clicks",
            "header": 0,
            "workspace": PROCESSED_DIR,
        }

    buys_clean = PROCESSED_DIR / "buys-sample-cleaned.csv"
    if buys_clean.is_file():
        options["Built-in Sample: Buys (buys-sample-cleaned.csv)"] = {
            "kind": "file",
            "path": buys_clean,
            "dataset_type": "buys",
            "header": 0,
            "workspace": WORKSPACES_ROOT / "buys_sample",
        }

    return options


@st.cache_data(show_spinner=False)
def load_dataset_flexible(path_str: str, dataset_type: str | None = None, nrows: int | None = None, header: Any = "infer") -> pd.DataFrame:
    """Load any supported dataset (CSV/TSV/TXT/DAT/Excel), parsing obvious datetime columns."""
    from src.data_loader import load_dataset

    path = Path(path_str)
    if dataset_type in {"clicks", "buys", "test"} and header == 0:
        df = pd.read_csv(path, nrows=nrows)
    elif dataset_type in {"clicks", "buys", "test"}:
        df = load_dataset(path, nrows=nrows, dataset_type=dataset_type)
    else:
        df = load_dataset(path, nrows=nrows, dataset_type=None)

    for col in df.columns:
        low = str(col).lower()
        if "time" in low or "date" in low:
            try:
                parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
                if parsed.notna().mean() > 0.7:
                    df[col] = parsed
            except Exception:
                pass
    return df


def load_entry_dataframe(entry: dict[str, Any], nrows: int | None = None) -> pd.DataFrame:
    if entry["kind"] == "dataframe":
        df = entry["df"].copy()
        return df.head(nrows) if nrows else df
    return load_dataset_flexible(
        str(entry["path"]),
        dataset_type=entry.get("dataset_type"),
        nrows=nrows,
        header=entry.get("header", "infer"),
    )


def detect_column_roles(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect any DataFrame and infer numeric, categorical, datetime, and session/item/time candidates."""
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []

    for col in df.columns:
        s = df[col]
        if pdt.is_datetime64_any_dtype(s):
            datetime_cols.append(col)
        elif pdt.is_numeric_dtype(s) and not pdt.is_bool_dtype(s):
            numeric_cols.append(col)
        else:
            # Check if string column is parseable datetime
            if pdt.is_object_dtype(s) or pdt.is_string_dtype(s):
                sample = s.dropna().astype(str).head(100)
                if not sample.empty:
                    try:
                        parsed = pd.to_datetime(sample, errors="coerce", utc=True)
                        if parsed.notna().mean() > 0.85:
                            datetime_cols.append(col)
                            continue
                    except Exception:
                        pass
            categorical_cols.append(col)

    def _pick(candidates: tuple[str, ...]) -> str | None:
        for kw in candidates:
            for col in df.columns:
                if str(col).strip().lower() == kw:
                    return col
        for kw in candidates:
            for col in df.columns:
                if kw in str(col).strip().lower():
                    return col
        return None

    session_guess = _pick(("session_id", "session", "invoice_no", "invoiceno", "order_id", "user_id", "customer_id", "visitorid"))
    item_guess = _pick(("item_id", "item", "product_id", "stockcode", "sku", "product", "movieid", "track_id"))
    time_guess = _pick(("timestamp", "event_time", "invoicedate", "order_date", "created_at", "datetime", "date", "time"))
    if time_guess is None and datetime_cols:
        time_guess = datetime_cols[0]

    return {
        "numeric": numeric_cols,
        "categorical": categorical_cols,
        "datetime": datetime_cols,
        "session_guess": session_guess,
        "item_guess": item_guess,
        "time_guess": time_guess,
    }


def get_active_workspace() -> tuple[Path, Path]:
    """
    Return (workspace_data_dir, workspace_model_dir) for the currently selected dataset.
    Defaults to root data/processed & models when using YooChoose clicks.
    """
    ws = st.session_state.get("active_workspace_dir")
    if ws:
        ws_path = Path(ws)
        if ws_path.resolve() == PROCESSED_DIR.resolve():
            return PROCESSED_DIR, MODEL_DIR
        return ws_path, ws_path / "models"
    return PROCESSED_DIR, MODEL_DIR


def set_active_workspace(workspace_dir: Path) -> None:
    st.session_state["active_workspace_dir"] = str(Path(workspace_dir))


def render_workspace_selector(key: str, label: str = "Active Dataset Workspace") -> dict[str, Any] | None:
    """
    Shared dataset/workspace dropdown used by every page. Keeps the choice in sync
    across pages and returns the selected dataset entry (or None if nothing is loaded).
    """
    datasets = get_available_datasets()
    if not datasets:
        return None
    labels = list(datasets.keys())
    cur_ws, _ = get_active_workspace()
    default_idx = 0
    for idx, lbl in enumerate(labels):
        if Path(datasets[lbl]["workspace"]).resolve() == cur_ws.resolve():
            default_idx = idx
            break
    chosen = st.selectbox(label, labels, index=default_idx, key=key)
    set_active_workspace(datasets[chosen]["workspace"])
    entry = dict(datasets[chosen])
    entry["label"] = chosen
    return entry


def run_dynamic_session_preprocessing(
    df: pd.DataFrame,
    session_col: str,
    item_col: str,
    time_col: str | None,
    output_dir: Path,
    min_session_len: int = 2,
    min_item_support: int = 5,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    extra_cols: list[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int], dict[str, Any]]:
    """
    Dynamic, schema-agnostic session preprocessing supporting string or integer IDs
    and optional timestamp columns (falls back to row order if no timestamp exists).
    """
    from src.preprocessing import (
        SCALE_COLUMNS,
        add_features,
        apply_scaler,
        fit_scaler,
        get_session_lists,
        temporal_split,
        drop_unseen_items,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    keep_cols = [session_col, item_col] + ([time_col] if time_col else [])
    for col in (extra_cols or []):
        if col in df.columns and col not in keep_cols:
            keep_cols.append(col)

    work = df[keep_cols].copy()
    work = work.dropna(subset=[session_col, item_col])

    # Normalize timestamps or synthesize monotonic sequence timestamps
    if time_col:
        work["timestamp"] = pd.to_datetime(work[time_col], errors="coerce", utc=True)
        work = work.dropna(subset=["timestamp"])
        has_real_time = True
    else:
        base_ts = pd.Timestamp("2020-01-01T00:00:00Z")
        work["timestamp"] = base_ts + pd.to_timedelta(np.arange(len(work)), unit="s")
        has_real_time = False

    # Map arbitrary string/int session & item values to clean integer IDs while keeping display maps
    raw_sess_vals = work[session_col].astype(str)
    raw_item_vals = work[item_col].astype(str)

    sess_codes, sess_uniques = pd.factorize(raw_sess_vals, sort=False)
    item_codes, item_uniques = pd.factorize(raw_item_vals, sort=False)
    # Try preserving numeric item IDs if all items are clean integers
    try:
        parsed_items = [int(x) for x in item_uniques]
        if len(set(parsed_items)) == len(item_uniques):
            orig_item_keys: list[Any] = parsed_items
        else:
            orig_item_keys = list(item_uniques)
    except ValueError:
        orig_item_keys = list(item_uniques)

    work["session_id"] = sess_codes.astype("int64") + 1
    work["item_id"] = item_codes.astype("int64") + 1
    raw_item_lookup = {i + 1: orig_item_keys[i] for i in range(len(orig_item_keys))}

    work = work.sort_values(["session_id", "timestamp"], kind="mergesort").reset_index(drop=True)

    # Filter rare items & short sessions iteratively
    filtered = work[["session_id", "item_id", "timestamp"]].copy()
    while True:
        before = len(filtered)
        counts = filtered["item_id"].map(filtered["item_id"].value_counts())
        filtered = filtered[counts >= min_item_support]
        lengths = filtered.groupby("session_id")["item_id"].transform("size")
        filtered = filtered[lengths >= min_session_len]
        if len(filtered) == before or filtered.empty:
            filtered = filtered.reset_index(drop=True)
            break

    if filtered.empty:
        raise ValueError(
            "No sessions remain after filtering. Try lowering `min_item_support` or `min_session_len`."
        )

    splits = temporal_split(filtered, train_frac=train_frac, val_frac=val_frac)
    if splits["train"].empty or splits["val"].empty or splits["test"].empty:
        raise ValueError(
            "One of train/val/test splits is empty. Try a larger dataset or lower thresholds."
        )

    # Build item2idx mapping original item ID (int or str) -> 1..N
    train_internal_items = np.sort(splits["train"]["item_id"].unique())
    internal2idx = {int(it): idx + 1 for idx, it in enumerate(train_internal_items)}
    orig_item2idx = {str(raw_item_lookup[int(it)]): idx + 1 for idx, it in enumerate(train_internal_items)}

    known_internal = set(internal2idx)
    splits["val"] = drop_unseen_items(splits["val"], known_internal, min_session_len)
    splits["test"] = drop_unseen_items(splits["test"], known_internal, min_session_len)

    if splits["val"].empty or splits["test"].empty:
        raise ValueError(
            "Validation or Test split became empty after dropping unseen training items. "
            "Try lowering `min_item_support` or adjusting split fractions."
        )

    item_freq = splits["train"]["item_id"].map(splits["train"]["item_id"].value_counts())
    item_freq_map = splits["train"]["item_id"].value_counts()

    featured: dict[str, pd.DataFrame] = {}
    for name, part in splits.items():
        part = part.copy()
        part["item_idx"] = part["item_id"].map(internal2idx).astype("int64")
        part["orig_item_id"] = part["item_id"].map(raw_item_lookup)
        featured[name] = add_features(part, item_freq_map)

    scaler = fit_scaler(featured["train"], columns=SCALE_COLUMNS)
    featured = {name: apply_scaler(part, scaler) for name, part in featured.items()}

    for name, part in featured.items():
        part.to_csv(output_dir / f"{name}.csv", index=False)

    with open(output_dir / "sessions.pkl", "wb") as f:
        pickle.dump({name: get_session_lists(part) for name, part in featured.items()}, f)
    with open(output_dir / "item2idx.json", "w", encoding="utf-8") as f:
        json.dump(orig_item2idx, f, indent=2)
    with open(output_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler, f, indent=2)

    # Save descriptive attribute lookup per original item if extra_cols exist
    if extra_cols:
        desc_df = df[[item_col] + [c for c in extra_cols if c in df.columns]].dropna(subset=[item_col]).drop_duplicates(subset=[item_col])
        desc_df.to_csv(output_dir / "item_metadata.csv", index=False)

    schema_info = {
        "session_col": session_col,
        "item_col": item_col,
        "time_col": time_col,
        "has_real_time": has_real_time,
        "extra_cols": extra_cols or [],
    }
    with open(output_dir / "schema.json", "w", encoding="utf-8") as f:
        json.dump(schema_info, f, indent=2)

    summary = {
        "raw_events": int(len(work)),
        "raw_sessions": int(work["session_id"].nunique()),
        "filtered_events": int(len(filtered)),
        "filtered_sessions": int(filtered["session_id"].nunique()),
        "n_items": int(len(orig_item2idx)),
        **{f"{n}_sessions": int(p["session_id"].nunique()) for n, p in featured.items()},
        **{f"{n}_events": int(len(p)) for n, p in featured.items()},
        "train_period": [str(featured["train"]["timestamp"].min()), str(featured["train"]["timestamp"].max())],
        "test_period": [str(featured["test"]["timestamp"].min()), str(featured["test"]["timestamp"].max())],
    }
    with open(output_dir / "preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return featured, orig_item2idx, summary


def load_workspace_processed(workspace_dir: Path) -> tuple[dict, dict]:
    """Load sessions.pkl and item2idx.json from any workspace (preserving string or int item keys)."""
    workspace_dir = Path(workspace_dir)
    with open(workspace_dir / "sessions.pkl", "rb") as f:
        sessions = pickle.load(f)
    with open(workspace_dir / "item2idx.json", encoding="utf-8") as f:
        raw_map = json.load(f)
    # Convert keys to int when all keys are numeric strings, otherwise keep str
    try:
        item2idx = {int(k): int(v) for k, v in raw_map.items()}
    except ValueError:
        item2idx = {str(k): int(v) for k, v in raw_map.items()}
    return sessions, item2idx


def run_dynamic_evaluation(workspace_dir: Path, model_dir: Path) -> dict[str, Any]:
    """Evaluate all available recommenders in any workspace and save model_comparison.json."""
    from src.deep_learning import TOP_K, load_model, load_sessions
    from src.ensemble import RankFusionEnsemble
    from src.model_evaluation import analyze_limitations, evaluate_with_timing, write_markdown_report
    from src.pattern_recommender import (
        PopularityBaseline,
        RecentItemsBaseline,
        load_recommender,
        popular_from_sessions,
    )

    sessions = load_sessions(workspace_dir / "sessions.pkl")
    train, test = sessions["train"], sessions["test"]

    popular = popular_from_sessions(train)
    models: list[tuple[str, Any]] = [
        ("Popularity Baseline", PopularityBaseline(popular)),
        ("Recent Items Baseline", RecentItemsBaseline(popular)),
    ]

    pattern_model = None
    if (workspace_dir / "pattern_recommender.pkl").is_file():
        pattern_model = load_recommender(workspace_dir)
        models.append(("Pattern Recommender (PrefixSpan)", pattern_model))

    gru_model, gru_meta = None, {"max_seq_len": 20}
    if (model_dir / "gru_next_item.pt").is_file():
        gru_model, gru_meta = load_model(model_dir)
        models.append(("GRU (Deep Learning)", gru_model))

    ens_res = read_json_safe(workspace_dir / "ensemble_results.json")
    bw = ens_res.get("best_weights", {})
    wp = float(bw.get("pattern_weight", 0.5))
    wg = float(bw.get("gru_weight", 0.5))
    if pattern_model is not None and gru_model is not None:
        models.append(("Rank-Fusion Ensemble", RankFusionEnsemble(pattern_model, gru_model, wp, wg)))

    rows = [evaluate_with_timing(name, model, test, k=TOP_K, mode="last") for name, model in models]
    rows_sorted = sorted(rows, key=lambda r: r[f"MRR@{TOP_K}"], reverse=True)
    observations, limitations = analyze_limitations(rows_sorted, gru_meta, wp, wg)

    rule_coverage = 0.0
    if pattern_model is not None:
        test_prefixes = [s[:-1] for s in test if len(s) >= 2]
        matched = sum(1 for p in test_prefixes if pattern_model.recommend_with_scores(p, k=1))
        rule_coverage = matched / len(test_prefixes) if test_prefixes else 0.0
        observations.append(
            f"Sequential rule coverage on test sessions: {matched}/{len(test_prefixes)} "
            f"({rule_coverage * 100:.1f}%) matched >= 1 mined PrefixSpan rule."
        )

    summary = {
        "k": TOP_K,
        "best_model": rows_sorted[0],
        "comparison": rows_sorted,
        "ensemble_weights": {"pattern_weight": wp, "gru_weight": wg},
        "pattern_rule_coverage": round(rule_coverage, 4),
        "observations": observations,
        "limitations": limitations,
    }
    with open(workspace_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_out = (
        REPORT_DIR / "model_evaluation_report.md"
        if workspace_dir.resolve() == PROCESSED_DIR.resolve()
        else workspace_dir / "model_evaluation_report.md"
    )
    write_markdown_report(summary, output_path=report_out)
    return summary


@st.cache_data(show_spinner=False)
def load_cleaned_csv_cached(path_str: str, nrows: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path_str, nrows=nrows)
    if "timestamp" in df.columns:
        try:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True, format="ISO8601")
        except (ValueError, TypeError):
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    return df


@st.cache_resource(show_spinner=False)
def load_processed_sessions_cached(workspace_str: str = str(PROCESSED_DIR)) -> tuple[dict, dict]:
    return load_workspace_processed(Path(workspace_str))


@st.cache_resource(show_spinner=False)
def load_pattern_model_cached(workspace_str: str = str(PROCESSED_DIR)):
    from src.pattern_recommender import load_recommender
    return load_recommender(Path(workspace_str))


@st.cache_resource(show_spinner=False)
def load_gru_model_cached(model_dir_str: str = str(MODEL_DIR)):
    from src.deep_learning import load_model
    return load_model(Path(model_dir_str))


@st.cache_data(show_spinner=False)
def load_mining_tables_cached(workspace_str: str = str(PROCESSED_DIR)):
    from src.sequential_mining import load_mining_results
    ws = Path(workspace_str)
    patterns, rules = load_mining_results(ws)
    csv_path = ws / "frequent_patterns.csv"
    table = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame()
    return patterns, rules, table


def pipeline_status(workspace_dir: Path = PROCESSED_DIR, model_dir: Path = MODEL_DIR) -> dict[str, bool]:
    """Return readiness flags for major pipeline artifacts in the active workspace."""
    clean_res = st.session_state.get("dynamic_clean_result")
    cleaned_ready = bool(
        isinstance(clean_res, dict)
        and clean_res.get("output_path")
        and Path(clean_res["output_path"]).is_file()
    ) or any(PROCESSED_DIR.glob("*-cleaned.csv"))
    return {
        "Cleaned Dataset": cleaned_ready,
        "Preprocessed Splits": (workspace_dir / "sessions.pkl").is_file(),
        "Sequential Rules": (workspace_dir / "rules.pkl").is_file(),
        "Pattern Recommender": (workspace_dir / "pattern_recommender.pkl").is_file(),
        "GRU Model": (model_dir / "gru_next_item.pt").is_file(),
        "Model Evaluation": (workspace_dir / "model_comparison.json").is_file(),
        "Tabular ML Models": (workspace_dir / "tabular_ml_results.json").is_file(),
    }
