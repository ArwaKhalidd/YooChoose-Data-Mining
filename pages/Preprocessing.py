"""Page: Dynamic Preprocessing & Feature Engineering for Any Dataset (Person 2, 3 & 5)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder, RobustScaler, StandardScaler
import streamlit as st

from pages._helpers import (
    detect_column_roles,
    get_available_datasets,
    load_entry_dataframe,
    load_sessionrec_module,
    read_json_safe,
    run_dynamic_session_preprocessing,
    set_active_workspace,
)
from src.preprocessing import ANALYSIS_ONLY_FEATURES, MODEL_FEATURES, SCALE_COLUMNS

st.title("⚙️ Dynamic Preprocessing & Feature Engineering")
st.caption(
    "Preprocess ANY dataset dynamically: map columns for Session-Based Recommendation "
    "OR prepare generic Tabular ML datasets (encoding, scaling, and splitting)."
)

datasets = get_available_datasets()
if not datasets:
    st.warning("No datasets found. Load or upload a dataset in **Data Explorer** first.")
    st.stop()

col_ds, col_lim = st.columns([2, 1])
selected_label = col_ds.selectbox("Active Dataset", list(datasets.keys()))
max_rows = col_lim.slider("Max rows to load (0 = full file)", 0, 500_000, 0, step=25_000)

entry = datasets[selected_label]
ws_dir = entry["workspace"]
set_active_workspace(ws_dir)

try:
    df_raw = load_entry_dataframe(entry, nrows=None if max_rows == 0 else int(max_rows))
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

roles = detect_column_roles(df_raw)
all_cols = list(df_raw.columns)

tab_sess, tab_tab, tab_fe = st.tabs([
    "1. Session / Sequence Preprocessing (Dynamic Mapping)",
    "2. Generic Tabular ML Preprocessing",
    "3. Auto Session Feature Engineering",
])

# ------------------------------------------------------------------
# Tab 1: Dynamic Session Preprocessing
# ------------------------------------------------------------------
with tab_sess:
    st.subheader("Map Columns & Build Leakage-Free Temporal Splits")
    st.caption(f"Target workspace: `{ws_dir}` (supports integer OR string IDs, and optional timestamps)")

    s_def = all_cols.index(roles["session_guess"]) if roles["session_guess"] in all_cols else 0
    i_def = all_cols.index(roles["item_guess"]) if roles["item_guess"] in all_cols else min(1, len(all_cols) - 1)
    t_opts = ["(Use row order)"] + all_cols
    t_def = t_opts.index(roles["time_guess"]) if roles["time_guess"] in t_opts else 0

    m1, m2, m3 = st.columns(3)
    session_col = m1.selectbox("Session / User / Order Column", all_cols, index=s_def, key="prep_sess_col")
    item_col = m2.selectbox("Item / Product Column", all_cols, index=i_def, key="prep_item_col")
    time_choice = m3.selectbox("Timestamp Column", t_opts, index=t_def, key="prep_time_col")
    extra_cols = st.multiselect(
        "Optional descriptive item columns (for Recommendation display, e.g., category/price)",
        [c for c in all_cols if c not in (session_col, item_col, time_choice)],
        default=[c for c in ("category", "price") if c in all_cols and c not in (session_col, item_col, time_choice)],
    )

    p1, p2, p3, p4 = st.columns(4)
    min_session_len = p1.number_input("Min session length", min_value=2, max_value=20, value=2)
    min_item_support = p2.number_input("Min item support", min_value=1, max_value=100, value=5 if len(df_raw) > 5000 else 1)
    train_frac = p3.slider("Train fraction", 0.50, 0.85, 0.70, 0.05)
    val_frac = p4.slider("Validation fraction", 0.05, 0.30, 0.15, 0.05)

    if session_col == item_col:
        st.error("Session column and Item column must be different.")
    elif train_frac + val_frac >= 0.95:
        st.error("Train + Validation must leave room for Test (< 0.95).")
    elif st.button("Run Session Preprocessing", type="primary"):
        try:
            with st.spinner("Filtering, splitting temporally, encoding items, and scaling features..."):
                _, _, summary = run_dynamic_session_preprocessing(
                    df=df_raw,
                    session_col=session_col,
                    item_col=item_col,
                    time_col=None if time_choice == "(Use row order)" else time_choice,
                    output_dir=ws_dir,
                    min_session_len=int(min_session_len),
                    min_item_support=int(min_item_support),
                    train_frac=float(train_frac),
                    val_frac=float(val_frac),
                    extra_cols=extra_cols,
                )
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success(f"Session preprocessing complete! Saved to `{ws_dir}`.")
            st.json(summary)
        except Exception as exc:
            st.error(f"Preprocessing failed: {exc}")

    st.divider()
    summary = read_json_safe(ws_dir / "preprocessing_summary.json")
    scaler = read_json_safe(ws_dir / "scaler.json")
    if summary:
        st.subheader("Workspace Preprocessing Summary")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Raw Events", f"{summary.get('raw_events', 0):,}")
        k2.metric("Filtered Events", f"{summary.get('filtered_events', 0):,}")
        k3.metric("Filtered Sessions", f"{summary.get('filtered_sessions', 0):,}")
        k4.metric("Encoded Items", f"{summary.get('n_items', 0):,}")

        split_df = pd.DataFrame([
            {"Split": "Train", "Sessions": summary.get("train_sessions", 0), "Events": summary.get("train_events", 0)},
            {"Split": "Validation", "Sessions": summary.get("val_sessions", 0), "Events": summary.get("val_events", 0)},
            {"Split": "Test", "Sessions": summary.get("test_sessions", 0), "Events": summary.get("test_events", 0)},
        ])
        c_left, c_right = st.columns([1.2, 1.0])
        with c_left:
            st.plotly_chart(px.bar(split_df, x="Split", y=["Sessions", "Events"], barmode="group", text_auto=True), use_container_width=True)
        with c_right:
            st.write("**Safe Model Features:**", MODEL_FEATURES)
            st.write("**Analysis-Only Features:**", ANALYSIS_ONLY_FEATURES)
            st.write("**Scaled Columns:**", SCALE_COLUMNS)
            if scaler:
                st.dataframe(pd.DataFrame(scaler).T, use_container_width=True)

# ------------------------------------------------------------------
# Tab 2: Generic Tabular ML Preprocessing
# ------------------------------------------------------------------
with tab_tab:
    st.subheader("Generic Tabular Preprocessing (Any Classification / Regression Dataset)")
    t_col = st.selectbox("Select Target Column (y)", all_cols, index=len(all_cols) - 1, key="tab_target")
    feat_cols = st.multiselect(
        "Select Feature Columns (X)",
        [c for c in all_cols if c != t_col],
        default=[c for c in all_cols if c != t_col and df_raw[c].nunique(dropna=True) < len(df_raw) * 0.95][:15]
        or [c for c in all_cols if c != t_col][:10],
    )

    tc1, tc2, tc3, tc4 = st.columns(4)
    missing_strategy = tc1.selectbox("Missing values", ["Impute (Median/Mode)", "Drop rows with missing"])
    cat_encoding = tc2.selectbox("Categorical encoding", ["One-Hot Encoding", "Ordinal Encoding"])
    scaler_name = tc3.selectbox("Numeric scaling", ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"])
    test_size = tc4.slider("Test split ratio", 0.10, 0.40, 0.20, 0.05)
    
    # --- Class imbalance (SMOTE) -------------------------------------------
    is_clf_target = (
        not pd.api.types.is_numeric_dtype(df_raw[t_col])
        or df_raw[t_col].nunique(dropna=True) <= 15
    )
    use_smote = st.checkbox(
        "Balance classes with SMOTE (applied to the TRAIN set only)",
        value=False,
        disabled=not is_clf_target,
        help="Creates synthetic samples for minority classes after the split, so the test set stays untouched.",
    )
    if is_clf_target:
        dist = df_raw[t_col].value_counts(dropna=True).head(15)
        st.caption("Class distribution (raw data): " + " | ".join(f"{k}: {v:,}" for k, v in dist.items()))
    if st.button("Run Tabular Preprocessing", type="primary", disabled=not feat_cols):
        try:
            with st.spinner("Encoding, scaling, and splitting tabular dataset..."):
                work = df_raw[feat_cols + [t_col]].dropna(subset=[t_col]).copy()
                if missing_strategy == "Drop rows with missing":
                    work = work.dropna()
                else:
                    for col in feat_cols:
                        if pd.api.types.is_numeric_dtype(work[col]):
                            work[col] = work[col].fillna(work[col].median())
                        else:
                            mode_val = work[col].mode()
                            work[col] = work[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")

                X = work[feat_cols].copy()
                y = work[t_col].copy()

                num_feats = [c for c in feat_cols if pd.api.types.is_numeric_dtype(X[c])]
                cat_feats = [c for c in feat_cols if c not in num_feats]

                # Split before fitting scalers/encoders to prevent data leakage
                stratify_y = y if (not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 15) and y.value_counts().min() >= 2 else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=float(test_size), random_state=42, stratify=stratify_y
                )

                if cat_feats:
                    if cat_encoding == "One-Hot Encoding":
                        # Limit high-cardinality categories to top 30 per column
                        for c in cat_feats:
                            top_cats = set(X_train[c].astype(str).value_counts().head(30).index)
                            X_train[c] = X_train[c].astype(str).where(X_train[c].astype(str).isin(top_cats), "__OTHER__")
                            X_test[c] = X_test[c].astype(str).where(X_test[c].astype(str).isin(top_cats), "__OTHER__")
                        X_train = pd.get_dummies(X_train, columns=cat_feats, drop_first=False, dtype=float)
                        X_test = pd.get_dummies(X_test, columns=cat_feats, drop_first=False, dtype=float)
                        X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)
                    else:
                        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                        X_train[cat_feats] = enc.fit_transform(X_train[cat_feats].astype(str))
                        X_test[cat_feats] = enc.transform(X_test[cat_feats].astype(str))

                scaler_obj = {
                    "StandardScaler": StandardScaler(),
                    "MinMaxScaler": MinMaxScaler(),
                    "RobustScaler": RobustScaler(),
                    "None": None,
                }[scaler_name]
                if scaler_obj is not None and num_feats:
                    X_train[num_feats] = scaler_obj.fit_transform(X_train[num_feats].astype(float))
                    X_test[num_feats] = scaler_obj.transform(X_test[num_feats].astype(float))
                                # SMOTE: only on the training set, after split + encoding + scaling (no leakage)
                smote_info = None
                if use_smote and is_clf_target:
                    from imblearn.over_sampling import SMOTE

                    class_counts = y_train.value_counts()
                    min_count = int(class_counts.min())
                    if min_count < 2:
                        st.warning("SMOTE skipped: every class needs at least 2 training samples.")
                    else:
                        before = {str(k): int(v) for k, v in class_counts.items()}
                        smote = SMOTE(k_neighbors=min(5, min_count - 1), random_state=42)
                        X_train, y_train = smote.fit_resample(X_train, y_train)
                        after = {str(k): int(v) for k, v in y_train.value_counts().items()}
                        smote_info = {"before": before, "after": after}
                train_out = X_train.copy()
                train_out[t_col] = y_train.values
                test_out = X_test.copy()
                test_out[t_col] = y_test.values

                ws_dir.mkdir(parents=True, exist_ok=True)
                train_out.to_csv(ws_dir / "tabular_train.csv", index=False)
                test_out.to_csv(ws_dir / "tabular_test.csv", index=False)
                tab_meta = {
                    "target": t_col,
                    "feature_columns": list(X_train.columns),
                    "raw_features": feat_cols,
                    "train_rows": int(len(train_out)),
                    "test_rows": int(len(test_out)),
                    "encoding": cat_encoding,
                    "scaling": scaler_name,
                    "smote": smote_info,
                }
                with open(ws_dir / "tabular_prep_meta.json", "w", encoding="utf-8") as f:
                    json.dump(tab_meta, f, indent=2)

            st.success(f"Tabular preprocessing ready! Train: {len(train_out):,} rows × {X_train.shape[1]} features | Test: {len(test_out):,} rows.")
            if smote_info:
                st.markdown("**SMOTE applied: class counts in the TRAIN set**")
                st.dataframe(
                    pd.DataFrame({"Before SMOTE": smote_info["before"], "After SMOTE": smote_info["after"]}),
                    use_container_width=True,
                )

            st.dataframe(train_out.head(20), use_container_width=True)
        except Exception as exc:
            st.error(f"Tabular preprocessing failed: {exc}")

    if (ws_dir / "tabular_prep_meta.json").is_file():
        tmeta = read_json_safe(ws_dir / "tabular_prep_meta.json")
        st.caption(
            f"Saved tabular split -> Target: `{tmeta.get('target')}`, "
            f"Features: {len(tmeta.get('feature_columns', []))}, "
            f"Train={tmeta.get('train_rows', 0):,}, Test={tmeta.get('test_rows', 0):,}"
        )

# ------------------------------------------------------------------
# Tab 3: Auto Session Feature Engineering
# ------------------------------------------------------------------
with tab_fe:
    st.subheader("Automated Session & Event Feature Engineering")
    fe_s = st.selectbox("Session column", all_cols, index=s_def, key="fe_s")
    fe_i = st.selectbox("Item column", all_cols, index=i_def, key="fe_i")
    fe_t = st.selectbox("Timestamp column", t_opts, index=t_def, key="fe_t")
    fe_rows = st.slider("Sample rows for feature generation", 1_000, 150_000, min(50_000, len(df_raw)), step=1_000)

    if st.button("Generate Event & Session Features", disabled=(fe_s == fe_i)):
        try:
            eda = load_sessionrec_module("eda")
            fe = load_sessionrec_module("feature_engineering")
            sample = df_raw.head(int(fe_rows))
            mapped = pd.DataFrame({"session_id": sample[fe_s], "item_id": sample[fe_i]})
            if fe_t == "(Use row order)":
                mapped["timestamp"] = pd.Timestamp("2020-01-01T00:00:00Z") + pd.to_timedelta(np.arange(len(mapped)), unit="s")
            else:
                mapped["timestamp"] = sample[fe_t]
            prep_df = eda.prepare(mapped)
            events_df, sess_df = fe.auto_feature_engineering(prep_df)
            ws_dir.mkdir(parents=True, exist_ok=True)
            events_df.to_csv(ws_dir / "features_events.csv", index=False)
            sess_df.to_csv(ws_dir / "features_sessions.csv", index=False)
            st.success(f"Generated {len(events_df):,} event rows and {len(sess_df):,} session rows in `{ws_dir}`.")
            st.write("New features:", fe.list_new_features(prep_df, events_df))
            st.dataframe(sess_df.head(20), use_container_width=True)
        except Exception as exc:
            st.error(f"Feature engineering failed: {exc}")
