"""
preprocessing.py - Person 3
---------------------------
بياخد الـ cleaned clicks من Person 1 ويطلّع:
  1. Sessions مرتبة بالوقت
  2. فلترة (sessions قصيرة + items نادرة)
  3. Train / Validation / Test مقسومين بالزمن (الـ Session كلها في قسم واحد)
  4. Label Encoding للـ items (0 = padding / مفيش item)
  5. Features مش بتعمل Data Leakage
  6. Feature Scaling (fit على الـ train بس)

الاستخدام:
    python -m src.preprocessing
أو من كود تاني:
    from src.preprocessing import run_preprocessing, load_processed
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

SESSION, ITEM, TIME = "session_id", "item_id", "timestamp"

BASE = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = BASE / "data" / "processed" / "clicks-sample-cleaned.csv"
DEFAULT_OUTPUT = BASE / "data" / "processed"

# الـ features اللي آمنة للتدريب (بتعتمد على اللي حصل قبل الحدث بس)
MODEL_FEATURES = [
    "prev_item", "prev_item_2", "position_in_session",
    "time_since_prev_sec", "hour", "weekday", "is_weekend", "item_frequency",
]
# الـ features دي بتتحسب على الـ Session كلها (فيها "مستقبل")، للتحليل بس مش للتدريب
ANALYSIS_ONLY_FEATURES = ["session_length", "is_last_event"]
SCALE_COLUMNS = ["time_since_prev_sec", "item_frequency", "position_in_session"]


# ========================= 1. Load =========================

def load_cleaned_clicks(path=DEFAULT_INPUT):
    """تحميل الـ cleaned clicks وتحديد Session / Item / Timestamp وترتيبهم بالوقت."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path}\nشغّل run_cleaning.py الأول عشان يطلّع الداتا النضيفة."
        )
    df = pd.read_csv(path, usecols=[SESSION, TIME, ITEM])
    df[TIME] = pd.to_datetime(df[TIME], errors="coerce", utc=True, format="ISO8601")
    df = df.dropna(subset=[SESSION, ITEM, TIME])
    df[SESSION] = df[SESSION].astype("int64")
    df[ITEM] = df[ITEM].astype("int64")
    # mergesort = stable: الأحداث اللي ليها نفس الـ timestamp بتفضل بترتيبها الأصلي
    return df.sort_values([SESSION, TIME], kind="mergesort").reset_index(drop=True)


# ========================= 2. Filtering =========================

def filter_sessions_items(df, min_session_len=2, min_item_support=5):
    """
    - شيل الـ items اللي ظهرت أقل من min_item_support مرة.
    - شيل الـ sessions اللي طولها أقل من min_session_len (مش ينفع نتوقع منها).
    بنكرر لحد ما الشكل يثبت لأن شيل حاجة بيأثر على التانية.
    """
    while True:
        before = len(df)
        counts = df[ITEM].map(df[ITEM].value_counts())
        df = df[counts >= min_item_support]
        lengths = df.groupby(SESSION)[ITEM].transform("size")
        df = df[lengths >= min_session_len]
        if len(df) == before:
            return df.reset_index(drop=True)


# ========================= 3. Temporal split =========================

def temporal_split(df, train_frac=0.70, val_frac=0.15):
    """
    ترتّب الـ sessions بوقت بدايتها: أقدم 70% train، بعدهم 15% validation، آخر 15% test.
    الـ Session الواحدة بتروح قسم واحد بس.
    """
    starts = df.groupby(SESSION)[TIME].min().sort_values(kind="mergesort")
    n = len(starts)
    n_train, n_val = int(n * train_frac), int(n * val_frac)
    ids = starts.index.to_numpy()
    groups = {
        "train": ids[:n_train],
        "val": ids[n_train:n_train + n_val],
        "test": ids[n_train + n_val:],
    }
    return {name: df[df[SESSION].isin(s)].copy() for name, s in groups.items()}


def drop_unseen_items(split_df, known_items, min_session_len=2):
    """الـ items اللي مش موجودة في الـ train مينفعش الموديل يتوقعها، فبنشيلها من val/test."""
    split_df = split_df[split_df[ITEM].isin(known_items)]
    lengths = split_df.groupby(SESSION)[ITEM].transform("size")
    return split_df[lengths >= min_session_len].copy()


# ========================= 4. Encoding =========================

def build_item_encoder(train_df):
    """item_id -> رقم من 1 لـ N (الصفر محجوز للـ padding / مفيش item)."""
    items = np.sort(train_df[ITEM].unique())
    return {int(item): idx + 1 for idx, item in enumerate(items)}


def encode_items(df, item2idx):
    df = df.copy()
    df["item_idx"] = df[ITEM].map(item2idx).astype("int64")
    return df


# ========================= 5. Features =========================

def add_features(df, item_freq):
    """
    Features على مستوى الحدث. لازم df يكون متسورت بـ session ثم timestamp.
    item_freq: Series بتكرار كل item في الـ train بس (عشان نتجنب Leakage).
    """
    df = df.sort_values([SESSION, TIME], kind="mergesort").copy()
    g = df.groupby(SESSION)

    df["position_in_session"] = g.cumcount() + 1
    df["prev_item"] = g["item_idx"].shift(1).fillna(0).astype("int64")
    df["prev_item_2"] = g["item_idx"].shift(2).fillna(0).astype("int64")
    df["next_item"] = g["item_idx"].shift(-1).astype("Int64")  # الـ label (فاضي في آخر حدث)

    df["time_since_prev_sec"] = g[TIME].diff().dt.total_seconds().fillna(0)
    df["hour"] = df[TIME].dt.hour
    df["weekday"] = df[TIME].dt.dayofweek
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

    df["item_frequency"] = df[ITEM].map(item_freq).fillna(0).astype("int64")

    # للتحليل بس (مش للتدريب)
    df["session_length"] = g[ITEM].transform("size")
    df["is_last_event"] = (df["position_in_session"] == df["session_length"]).astype(int)
    return df


# ========================= 6. Scaling =========================

def fit_scaler(train_df, columns=SCALE_COLUMNS):
    """log1p ثم standardization. المتوسط والانحراف من الـ train بس."""
    params = {}
    for col in columns:
        values = np.log1p(train_df[col].astype(float))
        std = float(values.std())
        params[col] = {"mean": float(values.mean()), "std": std if std > 0 else 1.0}
    return params


def apply_scaler(df, params):
    df = df.copy()
    for col, p in params.items():
        df[f"{col}_scaled"] = (np.log1p(df[col].astype(float)) - p["mean"]) / p["std"]
    return df


# ========================= Helpers for other members =========================

def get_session_lists(df, item_col="item_idx"):
    """[[3, 7, 12], [5, 3], ...] : كل Session كقائمة items مرتبة. بيستخدمها sequential_mining و GRU."""
    return df.groupby(SESSION, sort=False)[item_col].apply(list).tolist()


def training_examples(df):
    """الصفوف اللي ليها label (يعني من غير آخر حدث في كل Session)."""
    return df[df["next_item"].notna()].copy()


# ========================= Main pipeline =========================

def run_preprocessing(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT,
                      min_session_len=2, min_item_support=5,
                      train_frac=0.70, val_frac=0.15):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_cleaned_clicks(input_path)
    filtered = filter_sessions_items(raw, min_session_len, min_item_support)
    splits = temporal_split(filtered, train_frac, val_frac)

    item2idx = build_item_encoder(splits["train"])
    known = set(item2idx)
    splits["val"] = drop_unseen_items(splits["val"], known, min_session_len)
    splits["test"] = drop_unseen_items(splits["test"], known, min_session_len)

    item_freq = splits["train"][ITEM].value_counts()
    featured = {}
    for name, part in splits.items():
        part = encode_items(part, item2idx)
        featured[name] = add_features(part, item_freq)

    scaler = fit_scaler(featured["train"])
    featured = {name: apply_scaler(part, scaler) for name, part in featured.items()}

    # ---- Save ----
    for name, part in featured.items():
        part.to_csv(output_dir / f"{name}.csv", index=False)
    with open(output_dir / "sessions.pkl", "wb") as f:
        pickle.dump({name: get_session_lists(part) for name, part in featured.items()}, f)
    with open(output_dir / "item2idx.json", "w") as f:
        json.dump({str(k): v for k, v in item2idx.items()}, f)
    with open(output_dir / "scaler.json", "w") as f:
        json.dump(scaler, f, indent=2)

    summary = {
        "raw_events": len(raw), "raw_sessions": int(raw[SESSION].nunique()),
        "filtered_events": len(filtered), "filtered_sessions": int(filtered[SESSION].nunique()),
        "n_items": len(item2idx),
        **{f"{n}_sessions": int(p[SESSION].nunique()) for n, p in featured.items()},
        **{f"{n}_events": len(p) for n, p in featured.items()},
        "train_period": [str(featured["train"][TIME].min()), str(featured["train"][TIME].max())],
        "test_period": [str(featured["test"][TIME].min()), str(featured["test"][TIME].max())],
    }
    with open(output_dir / "preprocessing_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return featured, item2idx, summary


def load_processed(folder=DEFAULT_OUTPUT):
    """للأعضاء التانيين: تحميل كل الناتج بسطر واحد."""
    folder = Path(folder)
    with open(folder / "sessions.pkl", "rb") as f:
        sessions = pickle.load(f)
    with open(folder / "item2idx.json") as f:
        item2idx = {int(k): v for k, v in json.load(f).items()}
    return sessions, item2idx


if __name__ == "__main__":
    _, _, info = run_preprocessing()
    print("Preprocessing done!")
    for key, value in info.items():
        print(f"{key:20}: {value}")