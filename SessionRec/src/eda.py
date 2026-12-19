
import pandas as pd
import numpy as np

SESSION, ITEM, TIME = "session_id", "item_id", "timestamp"


_ALIASES = {
    SESSION: {"session_id", "sessionid", "session id", "session", "sid"},
    ITEM: {"item_id", "itemid", "item id", "item", "product_id", "product id"},
    TIME: {"timestamp", "time", "datetime", "date", "event_time", "time_stamp"},
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    يوحّد أسماء الأعمدة لـ session_id / item_id / timestamp:
    1) لو الأسماء مختلفة شوية (Session ID, Item ID, Timestamp...) بيعيد تسميتها.
    2) لو الملف من غير عناوين (أول صف بيانات) بيفترض ترتيب YooChoose: session, timestamp, item.
    3) لو لسه ناقص عمود، بيرفع خطأ واضح بأسماء الأعمدة الموجودة.
    """
    df = df.copy()
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace("-", "_")
        for std, names in _ALIASES.items():
            if key in names and std not in df.columns:
                rename[col] = std
    df = df.rename(columns=rename)

    if not {SESSION, ITEM, TIME}.issubset(df.columns):
       
        if len(df.columns) >= 3 and all(str(c).strip().lstrip("-").isdigit() for c in df.columns[[0, 2]]):
            raise ValueError(
                "الملف شكله من غير عناوين أعمدة. اقرأيه بـ header=None و names=['session_id','timestamp','item_id',...] "
                "أو اطلبي من Person 1 النسخة اللي فيها العناوين."
            )
        missing = {SESSION, ITEM, TIME} - set(df.columns)
        raise ValueError(f"أعمدة ناقصة: {sorted(missing)}. الأعمدة الموجودة: {list(df.columns)}")
    return df[[SESSION, ITEM, TIME] + [c for c in df.columns if c not in (SESSION, ITEM, TIME)]]


def read_dataset(path) -> pd.DataFrame:

    path = str(path)
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        first = f.readline().strip()
    first_cells = [c.strip() for c in first.split(",")]
    has_header = not (first_cells and first_cells[0].lstrip("-").isdigit())

    if has_header:
        return pd.read_csv(path)

    base = ["session_id", "timestamp", "item_id", "category"]
    n = len(first_cells)
    if n < 3:
        raise ValueError(f"الملف فيه {n} أعمدة بس؛ لازم 3 على الأقل (session, timestamp, item).")
    names = base[:n] if n <= 4 else base + [f"extra_{i}" for i in range(n - 4)]
    df = pd.read_csv(path, header=None, names=names)
    ok = df["timestamp"].astype(str).head(1000).str.contains(r"\d{4}-\d{2}-\d{2}").mean()
    if ok < 0.9:
        raise ValueError("عمود 2 مش تواريخ، يعني ترتيب الأعمدة في الملف مختلف عن YooChoose. "
                         "افتحي الملف وشوفي أي عمود هو session و timestamp و item.")
    return df


# ---------------------------------------------------------------- 0. تجهيز
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """يحوّل timestamp لتاريخ حقيقي، يشيل الصفوف الناقصة، ويرتب الأحداث جوّه كل Session."""
    df = standardize_columns(df)
    # ISO8601 بيقبل كل صيغ الوقت (مع/بدون كسور الثانية، مع/بدون timezone) من غير ما يحوّل صفوف لـ NaT
    try:
        df[TIME] = pd.to_datetime(df[TIME], errors="coerce", utc=True, format="ISO8601")
    except (ValueError, TypeError):
        df[TIME] = pd.to_datetime(df[TIME], errors="coerce", utc=True)
    df = df.dropna(subset=[SESSION, ITEM, TIME])
    # mergesort = ترتيب ثابت، فالأحداث اللي ليها نفس الوقت تفضل بترتيبها الأصلي
    return df.sort_values([SESSION, TIME], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------- 1. KPIs
def dataset_kpis(df: pd.DataFrame) -> dict:
    """أرقام سريعة للـ Dashboard (Person 5 هيعرضها)."""
    lens = df.groupby(SESSION).size()
    return {
        "Total events": int(len(df)),
        "Number of sessions": int(df[SESSION].nunique()),
        "Unique items": int(df[ITEM].nunique()),
        "Avg events / session": round(float(lens.mean()), 2),
        "Median events / session": float(lens.median()),
        "Start date": df[TIME].min(),
        "End date": df[TIME].max(),
    }


# ---------------------------------------------------------------- 2. Descriptive statistics
def descriptive_stats(series: pd.Series) -> dict:
    """Mean, Median, Mode, Std, Min, Max لأي عمود رقمي."""
    s = series.dropna()
    mode = s.mode()
    return {
        "mean": s.mean(),
        "median": s.median(),
        "mode": mode.iloc[0] if not mode.empty else np.nan,
        "std": s.std(),
        "min": s.min(),
        "max": s.max(),
    }


def describe_numeric_table(df: pd.DataFrame) -> pd.DataFrame:
    """جدول واحد فيه الإحصائيات لكل الأعمدة الرقمية."""
    cols = df.select_dtypes(include="number").columns
    return pd.DataFrame({c: descriptive_stats(df[c]) for c in cols}).T


def frequency_distribution(df: pd.DataFrame, col: str, top_n: int = 20) -> pd.DataFrame:
    """Frequency Distribution: كل قيمة اتكررت كام مرة + النسبة."""
    vc = df[col].value_counts().head(top_n)
    out = vc.rename_axis(col).reset_index(name="count")
    out["percent"] = (out["count"] / len(df) * 100).round(2)
    return out


def groupby_aggregation(df: pd.DataFrame, by: str, agg: dict) -> pd.DataFrame:
    """GroupBy عام. مثال: groupby_aggregation(df, 'item_id', {'session_id': 'nunique'})"""
    return df.groupby(by).agg(agg).reset_index()


# ---------------------------------------------------------------- 3. Session analysis
def session_table(df: pd.DataFrame) -> pd.DataFrame:
    """جدول فيه صف لكل Session: عدد الأحداث، عدد المنتجات المختلفة، المدة بالثواني."""
    g = df.groupby(SESSION)
    t = g.agg(
        n_events=(ITEM, "size"),
        n_unique_items=(ITEM, "nunique"),
        start=(TIME, "min"),
        end=(TIME, "max"),
    ).reset_index()
    t["duration_sec"] = (t["end"] - t["start"]).dt.total_seconds()
    return t


def top_items(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """أكتر المنتجات مشاهدة + في كام Session ظهرت."""
    out = df.groupby(ITEM).agg(views=(SESSION, "size"), sessions=(SESSION, "nunique"))
    return out.sort_values("views", ascending=False).head(n).reset_index()


def session_length_distribution(sessions: pd.DataFrame) -> pd.DataFrame:
    """توزيع أطوال الـ Sessions (كام Session طولها 1، 2، 3 ...)."""
    out = sessions["n_events"].value_counts().sort_index()
    return out.rename_axis("session_length").reset_index(name="n_sessions")


def next_item_transitions(df: pd.DataFrame, top_n: int = 20, exclude_self: bool = False) -> pd.DataFrame:
    """
    أكتر انتقالات A -> B تكرارًا (أهم جدول لفكرة Next-Item).
    exclude_self=True بيشيل الانتقالات من المنتج لنفسه (A -> A)، وبيبان فيها الانتقالات الحقيقية بين منتجين مختلفين.
    """
    nxt = df.groupby(SESSION)[ITEM].shift(-1)
    pairs = pd.DataFrame({"from_item": df[ITEM], "to_item": nxt}).dropna()
    pairs["to_item"] = pairs["to_item"].astype(df[ITEM].dtype)
    if exclude_self:
        pairs = pairs[pairs["from_item"] != pairs["to_item"]]
    out = pairs.value_counts().head(top_n).reset_index(name="count")
    return out


def self_transition_share(df: pd.DataFrame) -> float:
  
    nxt = df.groupby(SESSION)[ITEM].shift(-1)
    valid = nxt.notna()
    return float((df.loc[valid, ITEM] == nxt[valid]).mean() * 100) if valid.any() else 0.0


def most_common_sequences(df: pd.DataFrame, length: int = 3, top_n: int = 10,
                          exclude_repeats: bool = False) -> pd.DataFrame:
   
    seqs = df.groupby(SESSION)[ITEM].apply(list)
    counts = {}
    for items in seqs:
        for i in range(len(items) - length + 1):
            key = tuple(items[i:i + length])
            if exclude_repeats and any(key[j] == key[j + 1] for j in range(length - 1)):
                continue
            counts[key] = counts.get(key, 0) + 1
    out = pd.DataFrame(
        [(" -> ".join(map(str, k)), v) for k, v in counts.items()],
        columns=["sequence", "count"],
    )
    return out.sort_values("count", ascending=False).head(top_n).reset_index(drop=True)


def events_per_day(df: pd.DataFrame, drop_partial_edges: bool = True) -> pd.DataFrame:

    out = df.groupby(df[TIME].dt.date).size().rename("events").reset_index()
    out.columns = ["date", "events"]
    if drop_partial_edges and len(out) > 3:
        typical = out["events"].median()
        for idx in (out.index[-1], out.index[0]):
            if out.loc[idx, "events"] < 0.2 * typical:
                out = out.drop(idx)
    return out.reset_index(drop=True)


def activity_by_hour_weekday(df: pd.DataFrame) -> pd.DataFrame:
   
    tmp = pd.DataFrame({"weekday": df[TIME].dt.day_name(), "hour": df[TIME].dt.hour})
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pt = tmp.pivot_table(index="weekday", columns="hour", aggfunc="size", fill_value=0)
    return pt.reindex(days).fillna(0)


# ---------------------------------------------------------------- 4. Uni / Bi / Multivariate
def univariate_analysis(sessions: pd.DataFrame, col: str) -> dict:
    """Univariate: تحليل عمود واحد."""
    return descriptive_stats(sessions[col])


def bivariate_analysis(sessions: pd.DataFrame, x: str, y: str) -> dict:
    """Bivariate: العلاقة بين عمودين (Pearson + Spearman)."""
    return {
        "pearson": sessions[x].corr(sessions[y], method="pearson"),
        "spearman": sessions[x].corr(sessions[y], method="spearman"),
    }


def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Multivariate + Correlation: مصفوفة الارتباط لكل الأعمدة الرقمية."""
    num = df.select_dtypes(include="number")
    num = num.drop(columns=[c for c in num.columns if str(c).lower().endswith("_id")])   # الـ IDs مالهاش معنى في الارتباط
    return num.corr(method=method)


# ---------------------------------------------------------------- 5. Filtering
def filter_sessions(df, date_range=None, min_len=None, max_len=None, items=None):

    out = df
    if date_range:
        out = out[(out[TIME] >= pd.to_datetime(date_range[0])) &
                  (out[TIME] <= pd.to_datetime(date_range[1]))]
    if min_len is not None or max_len is not None:
        sizes = out.groupby(SESSION)[ITEM].transform("size")
        if min_len is not None:
            out = out[sizes >= min_len]
            sizes = sizes[out.index]
        if max_len is not None:
            out = out[sizes <= max_len]
    if items:
        keep = out.loc[out[ITEM].isin(items), SESSION].unique()
        out = out[out[SESSION].isin(keep)]
    return out
