"""Page: Dynamic Interactive Session Recommendation Engine (Person 5)."""
from __future__ import annotations

import random
import pandas as pd
import streamlit as st

from pages._helpers import (
    PROCESSED_DIR,
    get_active_workspace,
    get_available_datasets,
    load_gru_model_cached,
    load_mining_tables_cached,
    load_pattern_model_cached,
    load_processed_sessions_cached,
    read_json_safe,
    set_active_workspace,
)
from src.ensemble import RankFusionEnsemble
from src.pattern_recommender import PopularityBaseline, RecentItemsBaseline, popular_from_sessions

st.title("🎯 Interactive Session Recommendation Engine")
st.caption(
    "Works dynamically on ANY preprocessed session dataset (integer OR string item IDs): "
    "select a session, inspect viewed items & metadata, pick a model, and generate Top-K recommendations."
)

datasets = get_available_datasets()
if datasets:
    ws_options = {label: entry["workspace"] for label, entry in datasets.items()}
    ws_labels = list(ws_options.keys())
    cur_ws, _ = get_active_workspace()
    default_idx = 0
    for idx, lbl in enumerate(ws_labels):
        if ws_options[lbl].resolve() == cur_ws.resolve():
            default_idx = idx
            break
    chosen_ds = st.selectbox("Active Dataset Workspace", ws_labels, index=default_idx, key="rec_ws_selector")
    set_active_workspace(ws_options[chosen_ds])

ws_dir, model_dir = get_active_workspace()
st.caption(f"Workspace directory: `{ws_dir}`")

if not (ws_dir / "sessions.pkl").is_file():
    st.warning("No preprocessed sessions (`sessions.pkl`) found in this workspace. Run **Preprocessing & Features -> Session Preprocessing** first.")
    st.stop()

try:
    sessions, item2idx = load_processed_sessions_cached(str(ws_dir))
    idx2item = {v: k for k, v in item2idx.items()}
except Exception as exc:
    st.error(f"Could not load workspace sessions: {exc}")
    st.stop()


@st.cache_data(show_spinner=False)
def _load_item_metadata(workspace_str: str) -> dict[str, dict]:
    ws = Path(workspace_str)
    meta_csv = ws / "item_metadata.csv"
    if meta_csv.is_file():
        try:
            df_m = pd.read_csv(meta_csv)
            key_col = df_m.columns[0]
            other_cols = list(df_m.columns[1:])
            out = {}
            for _, row in df_m.iterrows():
                out[str(row[key_col])] = {c: row[c] for c in other_cols}
            return out
        except Exception:
            return {}
    # Fallback for default YooChoose clicks
    clicks_path = ws / "clicks-sample-cleaned.csv"
    if clicks_path.is_file():
        try:
            df_cat = pd.read_csv(clicks_path, usecols=["item_id", "category"], dtype={"item_id": "int64", "category": str})
            df_cat = df_cat.dropna().drop_duplicates(subset=["item_id"])
            return {str(it): {"category": cat} for it, cat in zip(df_cat["item_id"], df_cat["category"])}
        except Exception:
            return {}
    return {}


from pathlib import Path
item_meta = _load_item_metadata(str(ws_dir))


def _format_meta(orig_id) -> str:
    info = item_meta.get(str(orig_id))
    if not info:
        return "—"
    return " | ".join(f"{k}: {v}" for k, v in info.items() if pd.notna(v)) or "—"


popular_encoded = popular_from_sessions(sessions["train"])
pop_model = PopularityBaseline(popular_encoded)
recent_model = RecentItemsBaseline(popular_encoded)

pattern_model = None
if (ws_dir / "pattern_recommender.pkl").is_file():
    try:
        pattern_model = load_pattern_model_cached(str(ws_dir))
    except Exception as exc:
        st.warning(f"Could not load PatternRecommender: {exc}")

gru_model = None
if (model_dir / "gru_next_item.pt").is_file():
    try:
        gru_model, _ = load_gru_model_cached(str(model_dir))
    except Exception as exc:
        st.warning(f"Could not load GRU model: {exc}")

ens_cfg = read_json_safe(ws_dir / "ensemble_results.json").get("best_weights", {})
default_wp = float(ens_cfg.get("pattern_weight", 0.5))

# ------------------------------------------------------------------
# 1. Session Selection
# ------------------------------------------------------------------
st.subheader("1. Select or Build User Session")
input_mode = st.radio(
    "Session input source",
    ["Existing Session (Test / Validation)", "Custom Item Sequence"],
    horizontal=True,
)

prefix_encoded: list[int] = []
target_encoded: int | None = None

if input_mode == "Existing Session (Test / Validation)":
    s1, s2, s3, s4 = st.columns([1, 1, 1.2, 0.8])
    split_name = s1.selectbox("Split", ["test", "val"])
    min_sess_len = s2.slider("Min session length", min_value=2, max_value=15, value=3)
    eligible = [s for s in sessions[split_name] if len(s) >= min_sess_len]

    if not eligible:
        st.warning(f"No sessions in `{split_name}` have length >= {min_sess_len}.")
        st.stop()

    sess_key = f"rec_sess_{ws_dir.name}_{split_name}_{min_sess_len}"
    if sess_key not in st.session_state:
        st.session_state[sess_key] = 0
    if s4.button("🎲 Random Session"):
        st.session_state[sess_key] = random.randint(0, len(eligible) - 1)

    chosen_idx = s3.number_input(
        f"Session index (0 .. {len(eligible) - 1})",
        min_value=0,
        max_value=len(eligible) - 1,
        key=sess_key,
    )
    chosen_session = eligible[int(chosen_idx)]
    reveal_target = st.checkbox("Hold out last item as ground-truth target", value=True)
    if reveal_target and len(chosen_session) >= 2:
        prefix_encoded = chosen_session[:-1]
        target_encoded = chosen_session[-1]
    else:
        prefix_encoded = chosen_session
        target_encoded = None
else:
    top_popular_orig = [idx2item[idx] for idx in popular_encoded[:50] if idx in idx2item]
    c_multi, c_text = st.columns(2)
    picked_items = c_multi.multiselect(
        "Pick items from Top 50 popular catalog (in viewing order)",
        options=top_popular_orig,
        default=top_popular_orig[:2] if len(top_popular_orig) >= 2 else top_popular_orig,
    )
    manual_text = c_text.text_input("Or type comma-separated item IDs/names (overrides picker)", "")

    if manual_text.strip():
        raw_seq = [x.strip() for x in manual_text.split(",") if x.strip()]
    else:
        raw_seq = list(picked_items)

    def _lookup(val):
        if val in item2idx:
            return item2idx[val]
        if str(val) in item2idx:
            return item2idx[str(val)]
        if isinstance(val, str) and val.isdigit() and int(val) in item2idx:
            return item2idx[int(val)]
        return None

    unknown = [item for item in raw_seq if _lookup(item) is None]
    if unknown:
        st.warning(f"Unknown items not in training vocabulary (ignored): {unknown}")
    prefix_encoded = [idx for item in raw_seq if (idx := _lookup(item)) is not None]
    if not prefix_encoded:
        st.info("Select or enter at least one known item to generate recommendations.")
        st.stop()

# ------------------------------------------------------------------
# 2. Viewed Items
# ------------------------------------------------------------------
st.subheader("2. Items Viewed in This Session")
viewed_rows = [
    {
        "Step": step,
        "Item ID": str(idx2item.get(idx, idx)),
        "Encoded Idx": idx,
        "Attributes": _format_meta(idx2item.get(idx, idx)),
    }
    for step, idx in enumerate(prefix_encoded, 1)
]
st.dataframe(pd.DataFrame(viewed_rows), hide_index=True, use_container_width=True)

if target_encoded is not None:
    target_orig = idx2item.get(target_encoded, target_encoded)
    st.info(f"**Held-out Actual Next Item:** `{target_orig}` ({_format_meta(target_orig)})")

# ------------------------------------------------------------------
# 3. Model Selection & Scoring
# ------------------------------------------------------------------
st.subheader("3. Select Recommendation Model")
available_models = ["Popularity Baseline", "Recent Items Baseline"]
if pattern_model is not None:
    available_models.insert(0, "Pattern Recommender (PrefixSpan)")
if gru_model is not None:
    available_models.insert(0, "GRU (Deep Learning)")
if pattern_model is not None and gru_model is not None:
    available_models.insert(0, "Rank-Fusion Ensemble")

m_col1, m_col2, m_col3 = st.columns([1.4, 0.8, 1.0])
selected_model = m_col1.selectbox("Model", available_models)
top_k = m_col2.slider("Top-K Recommendations", min_value=5, max_value=20, value=10)
pattern_weight = m_col3.slider(
    "Ensemble Pattern Weight (GRU = 1 - w)",
    min_value=0.0,
    max_value=1.0,
    value=default_wp,
    step=0.05,
    disabled=(pattern_model is None or gru_model is None),
)


def _recommend_with_details(model_name: str, seq_idx: list[int], k: int) -> pd.DataFrame:
    score_map: dict[int, float] = {}
    if model_name == "Rank-Fusion Ensemble" and pattern_model and gru_model:
        ens = RankFusionEnsemble(pattern_model, gru_model, pattern_weight=pattern_weight, gru_weight=1.0 - pattern_weight)
        recs = ens.recommend(seq_idx, k=k)
        p_list = pattern_model.recommend(seq_idx, k=max(k * 5, 50))
        g_list = gru_model.recommend(seq_idx, k=max(k * 5, 50))
        total_w = pattern_weight + (1.0 - pattern_weight)
        wp = pattern_weight / total_w if total_w > 0 else 0.5
        wg = (1.0 - pattern_weight) / total_w if total_w > 0 else 0.5
        for r, it in enumerate(p_list, 1):
            score_map[it] = score_map.get(it, 0.0) + wp / (60 + r)
        for r, it in enumerate(g_list, 1):
            score_map[it] = score_map.get(it, 0.0) + wg / (60 + r)
    elif model_name == "Pattern Recommender (PrefixSpan)" and pattern_model:
        recs = pattern_model.recommend(seq_idx, k=k)
        score_map = dict(pattern_model.recommend_with_scores(seq_idx, k=max(k * 2, 20)))
    elif model_name == "GRU (Deep Learning)" and gru_model:
        import torch
        recs = gru_model.recommend(seq_idx, k=k)
        seq_trim = [int(x) for x in seq_idx if int(x) > 0][-gru_model.max_seq_len:]
        if seq_trim:
            x = torch.tensor([seq_trim], dtype=torch.long, device=gru_model.device)
            with torch.no_grad():
                probs = torch.softmax(gru_model.model(x, lengths=None)[0], dim=0)
            score_map = {it: float(probs[it].item()) for it in recs}
    elif model_name == "Recent Items Baseline":
        recs = recent_model.recommend(seq_idx, k=k)
    else:
        recs = pop_model.recommend(seq_idx, k=k)

    rows = []
    for rank, item_idx in enumerate(recs, 1):
        orig_id = idx2item.get(item_idx, item_idx)
        score = score_map.get(item_idx)
        is_hit = (target_encoded is not None and item_idx == target_encoded)
        rows.append({
            "Rank": rank,
            "Item ID": str(orig_id),
            "Attributes": _format_meta(orig_id),
            "Score / Prob": round(score, 5) if score is not None else "Fallback / Rank",
            "Matches Actual Next": "✅ HIT" if is_hit else "",
        })
    return pd.DataFrame(rows)


st.subheader(f"4. Top {top_k} Recommended Items — {selected_model}")
rec_df = _recommend_with_details(selected_model, prefix_encoded, top_k)
st.dataframe(rec_df, hide_index=True, use_container_width=True)

if target_encoded is not None:
    hits = rec_df.loc[rec_df["Matches Actual Next"] != "", "Rank"]
    if not hits.empty:
        hit_rank = int(hits.iloc[0])
        st.success(f"Hit! Actual next item `{idx2item.get(target_encoded)}` predicted at Rank #{hit_rank} (RR = {1.0 / hit_rank:.4f}).")
    else:
        st.warning(f"Miss: Actual next item `{idx2item.get(target_encoded)}` was not in Top {top_k}.")

with st.expander("Matched Sequential Rules & Side-by-Side Model Comparison"):
    if (ws_dir / "rules.pkl").is_file():
        _, rules, _ = load_mining_tables_cached(str(ws_dir))
        matched_rules = []
        for length in range(min(len(prefix_encoded), 3), 0, -1):
            ante = tuple(prefix_encoded[-length:])
            for nxt_idx, conf, sup in rules.get(ante, [])[:5]:
                matched_rules.append({
                    "Antecedent": " -> ".join(str(idx2item.get(a, a)) for a in ante),
                    "Predicted Next": str(idx2item.get(nxt_idx, nxt_idx)),
                    "Confidence": round(conf, 4),
                    "Support": sup,
                })
        if matched_rules:
            st.markdown("**Top Matched PrefixSpan Rules:**")
            st.dataframe(pd.DataFrame(matched_rules).head(10), hide_index=True, use_container_width=True)
        else:
            st.caption("No direct PrefixSpan rule matched the tail of this session.")

    side_by_side = {}
    for m_name in available_models:
        m_df = _recommend_with_details(m_name, prefix_encoded, 5)
        side_by_side[m_name] = [
            f"{r['Item ID']} {'✅' if r['Matches Actual Next'] else ''}".strip()
            for _, r in m_df.iterrows()
        ]
    st.dataframe(pd.DataFrame(side_by_side), use_container_width=True)
