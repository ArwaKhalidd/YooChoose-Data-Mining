"""Page: Dynamic ML, Deep Learning & Sequential Mining Models (Person 3, 4 & 5)."""
from __future__ import annotations

import json
import numpy as np
from src.tabular_eval import evaluate_classifier, evaluate_regressor
import pickle
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import streamlit as st

from pages._helpers import (
    get_active_workspace,
    load_gru_model_cached,
    load_mining_tables_cached,
    load_pattern_model_cached,
    load_processed_sessions_cached,
    read_json_safe,
    render_workspace_selector,
    set_active_workspace,
)
from src.deep_learning import evaluate_model, load_sessions, save_model, train_gru
from src.ensemble import RankFusionEnsemble, evaluate_ensemble
from src.pattern_recommender import (
    BOOST_DECAY,
    K as REC_K,
    PopularityBaseline,
    PatternRecommender,
    evaluate as evaluate_rec,
    popular_from_sessions,
    save_recommender,
)
from src.sequential_mining import build_rules, mine_patterns, run_mining

st.title("🧠 Machine Learning & Sequential Mining Models")
st.caption(
    "Train and inspect models for ANY active dataset workspace: Session Recommendation "
    "(PrefixSpan, Pattern Recommender, GRU, Rank-Fusion Ensemble) AND Generic Tabular ML "
    "(Classification / Regression)."
)

render_workspace_selector("ml_ws_selector")

ws_dir, model_dir = get_active_workspace()
st.caption(f"Workspace directory: `{ws_dir}`")

sessions_path = ws_dir / "sessions.pkl"
sessions_ready = sessions_path.is_file()
tabular_ready = (ws_dir / "tabular_train.csv").is_file() and (ws_dir / "tabular_test.csv").is_file()

tab_mining, tab_pattern, tab_gru, tab_ens, tab_tabular = st.tabs([
    "1. PrefixSpan Mining",
    "2. Pattern Recommender",
    "3. Deep Learning (GRU)",
    "4. Rank-Fusion Ensemble",
    "5. Generic Tabular ML",
])

# ------------------------------------------------------------------
# Tab 1: Sequential Pattern Mining (Workspace-aware)
# ------------------------------------------------------------------
with tab_mining:
    st.subheader("Frequent Sequential Pattern Mining (PrefixSpan)")
    if not sessions_ready:
        st.info("No `sessions.pkl` in this workspace yet. Run **Session Preprocessing** first.")

    c1, c2, c3 = st.columns(3)
    min_sup = c1.number_input("min_support_frac", min_value=0.00001, max_value=0.2, value=0.00003, step=0.00001, format="%.5f")
    max_len = c2.slider("max_pattern_len", min_value=2, max_value=5, value=3)
    max_sess = c3.number_input("max_sessions (0 = all train)", min_value=0, max_value=500_000, value=0, step=5_000)

    if st.button("Run PrefixSpan Mining", disabled=not sessions_ready):
        try:
            with st.spinner("Mining frequent sequential patterns on training sessions..."):
                _, _, _, info = run_mining(
                    folder=ws_dir,
                    min_support_frac=float(min_sup),
                    max_len=int(max_len),
                    max_sessions=int(max_sess) if max_sess > 0 else None,
                )
            st.cache_data.clear()
            st.success("PrefixSpan mining completed!")
            st.json(info)
        except Exception as exc:
            st.error(f"Mining failed: {exc}")

    if (ws_dir / "rules.pkl").is_file():
        patterns, rules, pat_tbl = load_mining_tables_cached(str(ws_dir))
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Frequent Patterns", f"{len(patterns):,}")
        m2.metric("Antecedents with Rules", f"{len(rules):,}")
        m3.metric("Multi-Item Patterns (>=2)", f"{len(pat_tbl):,}")

        if not pat_tbl.empty:
            top_p = pat_tbl.sort_values("support", ascending=False).head(15).iloc[::-1]
            fig_p = px.bar(
                top_p,
                x="support",
                y="pattern",
                color="length",
                orientation="h",
                title="Top 15 Frequent Sequential Patterns",
            )
            st.plotly_chart(fig_p, use_container_width=True)
            st.dataframe(pat_tbl.sort_values("support", ascending=False).head(25), hide_index=True, use_container_width=True)

        st.subheader("Inspect Rules for an Item Sequence")
        ante_query = st.text_input("Enter original item IDs / names (comma-separated)", "")
        if ante_query.strip() and sessions_ready:
            _, item2idx = load_processed_sessions_cached(str(ws_dir))
            idx2item = {v: k for k, v in item2idx.items()}
            raw_tokens = [x.strip() for x in ante_query.split(",") if x.strip()]
            encoded_list = []
            for tok in raw_tokens:
                if tok in item2idx:
                    encoded_list.append(item2idx[tok])
                elif tok.isdigit() and int(tok) in item2idx:
                    encoded_list.append(item2idx[int(tok)])
            encoded = tuple(encoded_list)
            matched = rules.get(encoded, []) if encoded else []
            if matched:
                rule_df = pd.DataFrame([
                    {"Next Item": idx2item.get(item, item), "Confidence": round(conf, 4), "Support": sup}
                    for item, conf, sup in matched
                ])
                st.dataframe(rule_df, hide_index=True, use_container_width=True)
            else:
                st.info("No mined rules matched that exact antecedent sequence.")
    else:
        st.info("No sequential mining rules saved in this workspace yet.")

# ------------------------------------------------------------------
# Tab 2: Pattern Recommender (Workspace-aware)
# ------------------------------------------------------------------
with tab_pattern:
    st.subheader("Pattern Recommender Tuning & Evaluation")
    if not sessions_ready:
        st.info("No `sessions.pkl` in this workspace yet. Run **Session Preprocessing** first.")

    if st.button("Run Pattern Recommender Tuning & Evaluation", disabled=not sessions_ready):
        try:
            with st.spinner("Tuning PrefixSpan support thresholds and evaluating on test set..."):
                sessions, item2idx = load_processed_sessions_cached(str(ws_dir))
                train, val, test = sessions["train"], sessions["val"], sessions["test"]
                popular = popular_from_sessions(train)
                grid_sup = [0.005, 0.001, 0.0001] if len(train) < 5000 else [0.0001, 0.00005, 0.00003]

                tuning = []
                best = None
                for frac in grid_sup:
                    pats, min_s = mine_patterns(train, frac, 3)
                    r_map = build_rules(pats)
                    for ex_seen in (False, True):
                        mdl = PatternRecommender(
                            rules=r_map,
                            popular_items=popular,
                            item2idx=item2idx,
                            exclude_seen=ex_seen,
                            session_boost=0.0,
                            boost_decay=BOOST_DECAY,
                        )
                        res_v = evaluate_rec(mdl, val, REC_K, "last")
                        tuning.append({
                            "min_support_frac": frac,
                            "min_support_sessions": min_s,
                            "exclude_seen": ex_seen,
                            "n_patterns": len(pats),
                            **res_v,
                        })
                        if best is None or res_v[f"MRR@{REC_K}"] > best[0]:
                            best = (res_v[f"MRR@{REC_K}"], frac, ex_seen, mdl)

                _, b_frac, b_ex, b_model = best
                results = {
                    "best_params": {
                        "min_support_frac": b_frac,
                        "exclude_seen": b_ex,
                        "session_boost": 0.0,
                        "boost_decay": BOOST_DECAY,
                        "max_pattern_len": 3,
                    },
                    "test_last_item": evaluate_rec(b_model, test, REC_K, "last"),
                    "test_all_positions": evaluate_rec(b_model, test, REC_K, "all"),
                    "baselines_test_last_item": {
                        "popularity": evaluate_rec(PopularityBaseline(popular), test, REC_K, "last")
                    },
                    "tuning_on_validation": tuning,
                }
                save_recommender(b_model, ws_dir)
                with open(ws_dir / "pattern_model_results.json", "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2)
            st.cache_resource.clear()
            st.success("Pattern Recommender evaluation completed!")
            st.json(results["best_params"])
        except Exception as exc:
            st.error(f"Pattern Recommender run failed: {exc}")

    pat_res = read_json_safe(ws_dir / "pattern_model_results.json")
    if pat_res:
        bp = pat_res.get("best_params", {})
        tl = pat_res.get("test_last_item", {})
        ta = pat_res.get("test_all_positions", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best min_support_frac", f"{bp.get('min_support_frac', 'N/A')}")
        c2.metric("Exclude Seen", str(bp.get("exclude_seen", False)))
        c3.metric("Test MRR@10 (last)", f"{tl.get('MRR@10', 0):.4f}")
        c4.metric("Test Recall@10 (last)", f"{tl.get('Recall@10', 0):.4f}")
        st.caption(f"Test all positions: MRR@10={ta.get('MRR@10', 0):.4f} | Recall@10={ta.get('Recall@10', 0):.4f} ({ta.get('n_cases', 0):,} cases)")

        tuning_df = pd.DataFrame(pat_res.get("tuning_on_validation", []))
        if not tuning_df.empty:
            tuning_df["min_support_label"] = tuning_df["min_support_frac"].astype(str)
            fig_pt = px.bar(
                tuning_df,
                x="min_support_label",
                y="MRR@10",
                color="exclude_seen",
                barmode="group",
                text_auto=".4f",
                title="Validation Tuning: MRR@10 by min_support_frac & exclude_seen",
            )
            st.plotly_chart(fig_pt, use_container_width=True)
            st.dataframe(tuning_df, hide_index=True, use_container_width=True)

# ------------------------------------------------------------------
# Tab 3: GRU Deep Learning (Workspace-aware)
# ------------------------------------------------------------------
with tab_gru:
    st.subheader("GRU Next-Item Deep Learning Model")
    with st.expander("Train / Retrain GRU Model for Active Workspace", expanded=not (model_dir / "gru_next_item.pt").is_file()):
        g1, g2, g3, g4 = st.columns(4)
        epochs = g1.slider("Epochs", min_value=1, max_value=15, value=6)
        embed_dim = g2.selectbox("Embed Dim", [32, 64, 128], index=1)
        hidden_dim = g3.selectbox("Hidden Dim", [64, 128, 256], index=1)
        lr = g4.selectbox("Learning Rate", [1e-3, 5e-4, 2e-3], index=0)

        if st.button("Train GRU Model", disabled=not sessions_ready):
            try:
                with st.spinner("Training GRUNextItem on workspace training prefixes..."):
                    sess = load_sessions(sessions_path)
                    model, device, meta = train_gru(
                        sess,
                        epochs=int(epochs),
                        lr=float(lr),
                        embed_dim=int(embed_dim),
                        hidden_dim=int(hidden_dim),
                    )
                    meta["best_hyperparameters"] = {"embed_dim": int(embed_dim), "hidden_dim": int(hidden_dim), "lr": float(lr)}
                    meta["tuning_trials"] = []
                    meta["test_metrics"] = evaluate_model(model, sess["test"], device, max_len=meta["max_seq_len"], mode="last")
                    model_dir.mkdir(parents=True, exist_ok=True)
                    save_model(model, meta, model_dir)
                    with open(ws_dir / "gru_model_results.json", "w", encoding="utf-8") as f:
                        json.dump(meta, f, indent=2)
                st.cache_resource.clear()
                st.success(f"GRU training completed and saved to `{model_dir}`!")
            except Exception as exc:
                st.error(f"GRU training failed: {exc}")

    gru_res = read_json_safe(ws_dir / "gru_model_results.json") or read_json_safe(model_dir / "gru_metadata.json")
    if gru_res:
        tm = gru_res.get("test_metrics", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Item Vocab", f"{gru_res.get('num_items', 0):,}")
        c2.metric("Best Val MRR@10", f"{gru_res.get('best_val_mrr10', 0):.4f}")
        c3.metric("Test MRR@10", f"{tm.get('MRR@10', 0):.4f}")
        c4.metric("Test Recall@10", f"{tm.get('Recall@10', 0):.4f}")

        if (model_dir / "gru_next_item.pt").is_file():
            try:
                gru_rec, _ = load_gru_model_cached(str(model_dir))
                with st.expander("PyTorch Model Architecture"):
                    st.code(str(gru_rec.model), language="text")
            except Exception as exc:
                st.warning(f"Could not load PyTorch weights: {exc}")

        history = gru_res.get("history", [])
        if history:
            hist_df = pd.DataFrame(history)
            fig_g = make_subplots(rows=1, cols=2, subplot_titles=("Training Loss", "Validation Recall@10 & MRR@10"))
            fig_g.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["train_loss"], mode="lines+markers", name="Train Loss"), row=1, col=1)
            fig_g.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["Recall@10"], mode="lines+markers", name="Val Recall@10"), row=1, col=2)
            fig_g.add_trace(go.Scatter(x=hist_df["epoch"], y=hist_df["MRR@10"], mode="lines+markers", name="Val MRR@10"), row=1, col=2)
            fig_g.update_layout(height=380)
            st.plotly_chart(fig_g, use_container_width=True)

        trials = gru_res.get("tuning_trials", [])
        if trials:
            st.subheader("Hyperparameter Tuning Trials")
            st.dataframe(pd.DataFrame(trials), hide_index=True, use_container_width=True)
    else:
        st.info("No GRU model trained in this workspace yet.")

# ------------------------------------------------------------------
# Tab 4: Rank-Fusion Ensemble (Workspace-aware)
# ------------------------------------------------------------------
with tab_ens:
    st.subheader("Rank-Fusion Ensemble (Pattern + GRU)")
    both_ready = (ws_dir / "pattern_recommender.pkl").is_file() and (model_dir / "gru_next_item.pt").is_file()
    if st.button("Tune & Evaluate Ensemble", disabled=not both_ready):
        try:
            with st.spinner("Tuning Reciprocal Rank Fusion weights on validation and evaluating on test..."):
                sess = load_sessions(sessions_path)
                p_mdl = load_pattern_model_cached(str(ws_dir))
                g_mdl, _ = load_gru_model_cached(str(model_dir))
                candidates = []
                for wp in (0.25, 0.5, 0.75):
                    ens = RankFusionEnsemble(p_mdl, g_mdl, wp, 1 - wp)
                    m_val = evaluate_ensemble(ens, sess["val"])
                    candidates.append({"pattern_weight": wp, "gru_weight": 1 - wp, **m_val})
                best = max(candidates, key=lambda x: x["MRR@10"])
                best_ens = RankFusionEnsemble(p_mdl, g_mdl, best["pattern_weight"], best["gru_weight"])
                test_metrics = evaluate_ensemble(best_ens, sess["test"])
                ens_res = {
                    "validation_trials": candidates,
                    "best_weights": best,
                    "test_metrics": test_metrics,
                }
                with open(ws_dir / "ensemble_results.json", "w", encoding="utf-8") as f:
                    json.dump(ens_res, f, indent=2)
            st.success("Ensemble evaluation completed!")
            st.json(test_metrics)
        except Exception as exc:
            st.error(f"Ensemble evaluation failed: {exc}")

    ens_res = read_json_safe(ws_dir / "ensemble_results.json")
    if ens_res:
        bw = ens_res.get("best_weights", {})
        tm = ens_res.get("test_metrics", {})
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Pattern Weight", f"{bw.get('pattern_weight', 0.5):.2f}")
        e2.metric("GRU Weight", f"{bw.get('gru_weight', 0.5):.2f}")
        e3.metric("Test MRR@10", f"{tm.get('MRR@10', 0):.4f}")
        e4.metric("Test Recall@10", f"{tm.get('Recall@10', 0):.4f}")

        trials_df = pd.DataFrame(ens_res.get("validation_trials", []))
        if not trials_df.empty:
            trials_df["weights"] = trials_df.apply(
                lambda r: f"Pattern={r['pattern_weight']:.2f} / GRU={r['gru_weight']:.2f}", axis=1
            )
            fig_e = px.bar(
                trials_df,
                x="weights",
                y=["Recall@10", "MRR@10"],
                barmode="group",
                text_auto=".4f",
                title="Ensemble Validation Weight Search",
            )
            st.plotly_chart(fig_e, use_container_width=True)
            st.dataframe(trials_df, hide_index=True, use_container_width=True)
    else:
        st.info("No ensemble results in this workspace yet.")

# ------------------------------------------------------------------
# Tab 5: Generic Tabular ML (Classification & Regression)
# ------------------------------------------------------------------
with tab_tabular:
    st.subheader("Generic Tabular ML (Any Classification / Regression Dataset)")
    if not tabular_ready:
        st.info(
            "No preprocessed tabular split found in this workspace. "
            "Go to **Preprocessing & Features -> Tab 2: Generic Tabular ML Preprocessing** first."
        )
    else:
        tmeta = read_json_safe(ws_dir / "tabular_prep_meta.json")
        target_col = tmeta.get("target")
        st.write(
            f"**Target:** `{target_col}` | **Features:** {len(tmeta.get('feature_columns', []))} | "
            f"**Train:** {tmeta.get('train_rows', 0):,} rows | **Test:** {tmeta.get('test_rows', 0):,} rows"
        )

        train_df = pd.read_csv(ws_dir / "tabular_train.csv")
        test_df = pd.read_csv(ws_dir / "tabular_test.csv")
        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]

        inferred_task = (
            "Classification"
            if (not pd.api.types.is_numeric_dtype(y_train) or y_train.nunique() <= 15)
            else "Regression"
        )
        task_choice = st.radio("ML Task Type", ["Classification", "Regression"], index=0 if inferred_task == "Classification" else 1, horizontal=True)

        if st.button("Train & Compare Tabular Models", type="primary"):
            try:
                with st.spinner(f"Training {task_choice} models..."):
                    results_rows = []
                    details = {}
                    trained_models = {}
                    positive_class = None
                    if task_choice == "Classification":
                        le = LabelEncoder()
                        y_tr_enc = le.fit_transform(y_train.astype(str))
                        # Filter unseen test labels safely
                        valid_mask = y_test.astype(str).isin(set(le.classes_))
                        X_te_eval = X_test[valid_mask]
                        y_te_enc = le.transform(y_test[valid_mask].astype(str))
                        if len(le.classes_) == 2:
                            positive_class = str(le.classes_[1])

                        candidates = {
                            "Logistic Regression": LogisticRegression(max_iter=1000),
                            "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
                            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
                        }
                        for name, clf in candidates.items():
                            clf.fit(X_train, y_tr_enc)
                            row, det = evaluate_classifier(clf, X_te_eval, y_te_enc, le.classes_)
                            results_rows.append({"model": name, **row})
                            details[name] = det
                            trained_models[name] = clf
                        results_rows.sort(key=lambda r: r["F1"], reverse=True)
                    else:
                        y_tr_num = pd.to_numeric(y_train, errors="coerce")
                        y_te_num = pd.to_numeric(y_test, errors="coerce")
                        tr_ok = y_tr_num.notna()
                        te_ok = y_te_num.notna()
                        candidates = {
                            "Ridge Regression": Ridge(alpha=1.0),
                            "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
                            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
                        }
                        for name, reg in candidates.items():
                            reg.fit(X_train[tr_ok], y_tr_num[tr_ok])
                            row = evaluate_regressor(reg, X_test[te_ok], y_te_num[te_ok])
                            results_rows.append({"model": name, **row})
                            trained_models[name] = reg
                        results_rows.sort(key=lambda r: r["R2"], reverse=True)

                    best_name = results_rows[0]["model"]
                    with open(ws_dir / "best_tabular_model.pkl", "wb") as f:
                        pickle.dump(trained_models[best_name], f)

                    tab_payload = {
                        "task_type": task_choice.lower(),
                        "target": target_col,
                        "best_model": best_name,
                        "positive_class": positive_class,
                        "models": results_rows,
                        "details": details,
                    }
                    with open(ws_dir / "tabular_ml_results.json", "w", encoding="utf-8") as f:
                        json.dump(tab_payload, f, indent=2)
                st.success(f"Best {task_choice} Model: **{best_name}** (saved to `best_tabular_model.pkl`).")
            except Exception as exc:
                st.error(f"Tabular ML training failed: {exc}")

        tab_res = read_json_safe(ws_dir / "tabular_ml_results.json")
        if tab_res and tab_res.get("models"):
            res_df = pd.DataFrame(tab_res["models"])
            st.dataframe(res_df, hide_index=True, use_container_width=True)
            metric_cols = [c for c in res_df.columns if c != "model"]
            plot_metric = st.selectbox("Metric to plot", metric_cols, key="tab_plot_metric")
            st.plotly_chart(
                px.bar(res_df, x="model", y=plot_metric, text_auto=".4f", title=f"Tabular ML Comparison ({plot_metric})"),
                use_container_width=True,
            )

            det_all = tab_res.get("details") or {}
            if tab_res.get("task_type") == "classification" and det_all:
                if tab_res.get("positive_class"):
                    st.caption(
                        f"Binary classification: Precision / Recall / F1 are computed for the positive class "
                        f"`{tab_res['positive_class']}`."
                    )
                else:
                    st.caption("Multiclass: Precision / Recall / F1 are weighted averages; ROC-AUC is one-vs-rest (weighted).")

                st.markdown("#### Confusion Matrix")
                cm_model = st.selectbox("Model", list(det_all.keys()), key="tab_cm_model")
                det = det_all[cm_model]
                fig_cm = px.imshow(
                    np.array(det["confusion_matrix"]),
                    x=det["classes"], y=det["classes"],
                    text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    title=f"Confusion Matrix - {cm_model}",
                )
                st.plotly_chart(fig_cm, use_container_width=True)

                st.markdown("#### ROC Curve")
                roc_models = {n: d["roc"] for n, d in det_all.items() if d.get("roc")}
                if roc_models:
                    fig_roc = go.Figure()
                    for n, r in roc_models.items():
                        fig_roc.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{n} (AUC={r['auc']:.3f})"))
                    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
                    fig_roc.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
                    st.plotly_chart(fig_roc, use_container_width=True)
                else:
                    st.caption("ROC curve is drawn for binary classification only. Multiclass AUC is in the table above.")