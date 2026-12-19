"""
feature_engineering.py  -  Person 2 (+ تنسيق مع Person 3)
---------------------------------------------------------
Automated Feature Engineering (Bonus): الدالة الرئيسية auto_feature_engineering(df)
بتبني Features جديدة تلقائيًا من غير ما المستخدم يحدد أي حاجة.

تنبيه مهم لـ Person 3 (Data Leakage):
  - next_item هو الـ label، وآخر حدث في كل Session قيمته NaN (لازم يتشال من التدريب).
  - session_length و is_last_event و time_since_start_sec و item_frequency محسوبين على الداتا كلها
    (بما فيها أحداث "مستقبلية" وبيانات التست). عشان الموديل يتدرب بشكل سليم: استخدم فقط
    الـ features اللي بتعتمد على اللي حصل قبل الحدث (prev_item, prev_item_2, position_in_session,
    time_since_prev_sec, hour, weekday)، واحسب item_frequency من بيانات الـ train بس.

Person 3 ممكن يستدعيها في preprocessing.py:
    from src.feature_engineering import auto_feature_engineering
    df_feat, sess_feat = auto_feature_engineering(df)
"""
import numpy as np
import pandas as pd

SESSION, ITEM, TIME = "session_id", "item_id", "timestamp"


def add_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features على مستوى الحدث (صف لكل click)."""
    df = df.sort_values([SESSION, TIME], kind="mergesort").copy()
    g = df.groupby(SESSION)

    df["position_in_session"] = g.cumcount() + 1                 # ترتيب الحدث
    df["session_length"] = g[ITEM].transform("size")             # طول الـ Session
    df["is_last_event"] = (df["position_in_session"] == df["session_length"]).astype(int)

    df["prev_item"] = g[ITEM].shift(1)                           # آخر منتج قبل ده
    df["prev_item_2"] = g[ITEM].shift(2)
    df["next_item"] = g[ITEM].shift(-1)                          # الـ label المطلوب توقعه

    df["time_since_prev_sec"] = g[TIME].diff().dt.total_seconds().fillna(0)
    df["time_since_start_sec"] = (df[TIME] - g[TIME].transform("min")).dt.total_seconds()

    # Time-related features
    df["hour"] = df[TIME].dt.hour
    df["weekday"] = df[TIME].dt.dayofweek
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

    # Item popularity (كام مرة المنتج اتشاف في الداتا كلها)
    df["item_frequency"] = df[ITEM].map(df[ITEM].value_counts())
    df["item_popularity_rank"] = df["item_frequency"].rank(method="dense", ascending=False)

    # هل المنتج ده اتشاف قبل كده في نفس الـ Session؟
    df["is_repeat_view"] = df.duplicated(subset=[SESSION, ITEM]).astype(int)
    return df


def build_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features على مستوى الـ Session (صف لكل Session)."""
    g = df.groupby(SESSION)
    s = g.agg(
        n_events=(ITEM, "size"),
        n_unique_items=(ITEM, "nunique"),
        start=(TIME, "min"),
        end=(TIME, "max"),
        first_item=(ITEM, "first"),
        last_item=(ITEM, "last"),
    ).reset_index()
    s["duration_sec"] = (s["end"] - s["start"]).dt.total_seconds()
    s["repeat_ratio"] = 1 - s["n_unique_items"] / s["n_events"]
    s["avg_time_between_events"] = np.where(
        s["n_events"] > 1, s["duration_sec"] / (s["n_events"] - 1).clip(lower=1), 0
    )
    s["start_hour"] = s["start"].dt.hour
    s["start_weekday"] = s["start"].dt.dayofweek

    # متوسط شعبية المنتجات اللي في الـ Session
    # (vectorized: أسرع بكتير من apply على كل Session)
    freq = df[ITEM].value_counts()
    pop = df[ITEM].map(freq).astype(float)
    s["avg_item_popularity"] = pop.groupby(df[SESSION]).mean().reindex(s[SESSION]).values
    return s


def auto_feature_engineering(df: pd.DataFrame):

    event_df = add_event_features(df)
    session_df = build_session_features(df)
    return event_df, session_df


def list_new_features(original: pd.DataFrame, engineered: pd.DataFrame) -> list:
   
    return [c for c in engineered.columns if c not in original.columns]
