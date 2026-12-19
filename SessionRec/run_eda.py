
from pathlib import Path

import pandas as pd
from src import eda, visualizations as viz

BASE_DIR = Path(__file__).resolve().parent.parent
DATA = BASE_DIR / "data" / "processed" / "clicks-sample-cleaned.csv"

FIG = Path(__file__).resolve().parent / "outputs" / "eda" / "figures"
TAB = Path(__file__).resolve().parent / "outputs" / "eda" / "tables"   # فولدر جديد (مش reports) عشان مايتخلطش بتقارير الفريق
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)

df = eda.prepare(eda.read_dataset(DATA))

# ---------- 1) KPIs ----------
print("== KPIs ==")
for k, v in eda.dataset_kpis(df).items():
    print(f"{k}: {v}")

sessions = eda.session_table(df)
single = (sessions["n_events"] == 1).mean() * 100
print(f"Sessions with a single event: {single:.1f}%")
print(f"Transitions where next item == current item (A -> A): {eda.self_transition_share(df):.1f}%")

# ---------- 2) Descriptive + Univariate ----------
print("\n== Univariate analysis ==")
for col in ["n_events", "n_unique_items", "duration_sec"]:
    print(col, {k: round(float(v), 2) for k, v in eda.univariate_analysis(sessions, col).items()})

# ---------- 3) GroupBy & Aggregation ----------
df["hour"] = df["timestamp"].dt.hour
df["weekday"] = df["timestamp"].dt.day_name()
events_by_hour = eda.groupby_aggregation(df, "hour", {"session_id": "nunique", "item_id": "size"}) \
    .rename(columns={"session_id": "n_sessions", "item_id": "n_events"})
sessions["start_hour"] = sessions["start"].dt.hour
len_by_hour = eda.groupby_aggregation(sessions, "start_hour",
                                      {"n_events": ["mean", "median"], "duration_sec": "mean"})
len_by_hour.columns = ["start_hour", "mean_len", "median_len", "mean_duration"]

# ---------- 4) الجداول ----------
tables = {
    "numeric_stats": eda.describe_numeric_table(sessions[["n_events", "n_unique_items", "duration_sec"]]),
    "top_items": eda.top_items(df, 20),
    "item_frequency": eda.frequency_distribution(df, "item_id", 20),
    "hour_frequency": eda.frequency_distribution(df, "hour", 24),
    "weekday_frequency": eda.frequency_distribution(df, "weekday", 7),
    "events_by_hour": events_by_hour,
    "session_len_by_start_hour": len_by_hour,
    "session_length_dist": eda.session_length_distribution(sessions),
    "transitions": eda.next_item_transitions(df, 30),
    "transitions_no_self": eda.next_item_transitions(df, 30, exclude_self=True),
    "sequences_len2": eda.most_common_sequences(df, 2, 20),
    "sequences_len3": eda.most_common_sequences(df, 3, 20),
    "sequences_len3_no_repeats": eda.most_common_sequences(df, 3, 20, exclude_repeats=True),
    "correlation": eda.correlation_matrix(sessions),
}
for name, t in tables.items():
    t.to_csv(TAB / f"{name}.csv", index=name in ("numeric_stats", "correlation"))

# ---------- 5) Bivariate / Multivariate ----------
print("\n== Bivariate: n_events vs duration_sec ==")
print(eda.bivariate_analysis(sessions, "n_events", "duration_sec"))

# ---------- 6) Interactive filtering (مثال) ----------
long_df = eda.filter_sessions(df, min_len=3)
print(f"\n== Filter example: sessions with >= 3 events -> {long_df['session_id'].nunique():,} sessions")

# ---------- 7) الرسومات ----------
top8 = tables["top_items"].head(8)[["item_id", "views"]].astype({"item_id": str})
others = pd.DataFrame({"item_id": ["Others"], "views": [len(df) - int(top8["views"].sum())]})
pie_df = pd.concat([top8, others], ignore_index=True)

short = sessions[sessions.n_events <= 30]
dur = sessions[(sessions.duration_sec > 0) & (sessions.duration_sec <= sessions.duration_sec.quantile(0.99))]
figs = {
    "hist_session_length": viz.histogram(short, "n_events", title="Distribution of events per session"),
    "hist_session_duration": viz.histogram(dur, "duration_sec", title="Session duration (sec, 99% of sessions)"),
    "bar_top_items": viz.bar_chart(tables["top_items"].head(15), "item_id", "views", "Top 15 items"),
    "pie_top_items": viz.pie_chart(pie_df, "item_id", "views", "Share of views: top 8 items vs all others"),
    "box_session_length": viz.box_plot(short, "n_events"),
    "box_session_duration": viz.box_plot(dur, "duration_sec"),
    "scatter_len_vs_duration": viz.scatter_plot(sessions.sample(min(5000, len(sessions)), random_state=1),
                                                "n_events", "duration_sec"),
    "line_events_per_day": viz.line_chart(eda.events_per_day(df), "date", "events", "Events per day"),
    "line_events_by_hour": viz.line_chart(events_by_hour, "hour", "n_events", "Events by hour of day"),
    "heatmap_correlation": viz.correlation_heatmap(tables["correlation"]),
    "heatmap_activity": viz.activity_heatmap(eda.activity_by_hour_weekday(df)),
    "transitions": viz.transitions_chart(tables["transitions"]),
    "transitions_no_self": viz.transitions_chart(tables["transitions_no_self"]),
    "sequences_len3": viz.bar_chart(tables["sequences_len3"].head(15), "sequence", "count",
                                    "Most common 3-item sequences", horizontal=True),
    "sequences_len3_no_repeats": viz.bar_chart(tables["sequences_len3_no_repeats"].head(15), "sequence", "count",
                                               "Most common 3-item sequences (no repeated items)", horizontal=True),
    "session_length_chart": viz.session_length_chart(tables["session_length_dist"]),
}
for name, fig in figs.items():
    fig.write_html(FIG / f"{name}.html")
print(f"\nSaved {len(tables)} tables -> {TAB}\nSaved {len(figs)} figures -> {FIG}")
