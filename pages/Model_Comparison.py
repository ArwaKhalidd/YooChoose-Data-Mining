"""Page: Dynamic Model Comparison & Evaluation for Any Workspace (Person 4 & Person 5)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pages._helpers import (
    get_active_workspace,
    read_json_safe,
    render_workspace_selector,
    run_dynamic_evaluation,
)

st.title("🏆 Model Comparison & Evaluation")
st.caption(
    "Compare Session Recommendation models (Baselines, PrefixSpan, GRU, Rank-Fusion Ensemble) "
    "and/or Tabular ML models (Classification / Regression) for the active dataset workspace."
)

render_workspace_selector("comp_ws_selector")

ws_dir, model_dir = get_active_workspace()
st.caption(f"Workspace directory: `{ws_dir}`")

sessions_ready = (ws_dir / "sessions.pkl").is_file()
tab_session, tab_ml = st.tabs(["Session Recommendation Comparison", "Tabular ML Comparison"])

with tab_session:
    if st.button("Re-run Session Model Evaluation", type="primary", disabled=not sessions_ready):
        try:
            with st.spinner("Evaluating all available session models on held-out test set..."):
                run_dynamic_evaluation(ws_dir, model_dir)
            st.success("Unified evaluation completed!")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")

    comp = read_json_safe(ws_dir / "model_comparison.json")
    if not comp:
        st.info("No session model comparison found in this workspace yet.")
    else:
        best = comp.get("best_model", {})
        weights = comp.get("ensemble_weights", {})

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model", best.get("model", "N/A"))
        k2.metric("Best MRR@10", f"{best.get('MRR@10', 0):.4f}")
        k3.metric("Best HitRate / Recall@10", f"{best.get('Recall@10', 0):.4f}")
        k4.metric("PrefixSpan Rule Coverage", f"{comp.get('pattern_rule_coverage', 0) * 100:.1f}%")

        st.caption(
            f"Ensemble weights: Pattern={weights.get('pattern_weight', 0.5):.2f}, "
            f"GRU={weights.get('gru_weight', 0.5):.2f} | Test cases={best.get('n_cases', 0):,}"
        )

        comp_df = pd.DataFrame(comp.get("comparison", []))
        if not comp_df.empty:
            display_df = comp_df.copy()
            for col in ("HitRate@10", "Recall@10", "MRR@10"):
                if col in display_df.columns:
                    display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
            st.dataframe(display_df, hide_index=True, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                fig_metrics = px.bar(
                    comp_df,
                    x="model",
                    y=["Recall@10", "MRR@10"],
                    barmode="group",
                    text_auto=".4f",
                    title="Accuracy Comparison (Recall@10 vs MRR@10)",
                )
                fig_metrics.update_layout(xaxis_tickangle=-18, height=430)
                st.plotly_chart(fig_metrics, use_container_width=True)
            with c2:
                fig_tradeoff = px.scatter(
                    comp_df,
                    x="eval_seconds",
                    y="MRR@10",
                    size="Recall@10",
                    color="model",
                    text="model",
                    title="Accuracy (MRR@10) vs Inference Speed (seconds)",
                )
                fig_tradeoff.update_traces(textposition="top center")
                fig_tradeoff.update_layout(showlegend=False, height=430)
                st.plotly_chart(fig_tradeoff, use_container_width=True)

        col_obs, col_lim = st.columns(2)
        with col_obs:
            st.subheader("Key Findings")
            for obs in comp.get("observations", []):
                st.markdown(f"- {obs}")
        with col_lim:
            st.subheader("Known Limitations")
            for lim in comp.get("limitations", []):
                st.markdown(f"- {lim}")

with tab_ml:
    tab_res = read_json_safe(ws_dir / "tabular_ml_results.json")
    if not tab_res or not tab_res.get("models"):
        st.info(
            "No tabular ML evaluation found in this workspace yet. "
            "Train models in **ML & Mining Models -> Generic Tabular ML**."
        )
    else:
        task_type = str(tab_res.get("task_type", "")).lower()
        st.subheader(f"{task_type.title()} Models on Target `{tab_res.get('target')}`")
        st.success(f"Best Model: **{tab_res.get('best_model')}**")

        tdf = pd.DataFrame(tab_res["models"])
        st.dataframe(tdf, hide_index=True, use_container_width=True)

        metric_cols = [c for c in tdf.columns if c != "model"]
        if metric_cols:
            st.plotly_chart(
                px.bar(
                    tdf,
                    x="model",
                    y=metric_cols,
                    barmode="group",
                    text_auto=".4f",
                    title="Tabular ML Metrics Comparison",
                ),
                use_container_width=True,
            )

        details_map: dict[str, dict] = tab_res.get("details") or {}
        if task_type == "classification" and details_map:
            st.divider()
            st.subheader("Confusion Matrix, Precision / Recall & ROC-AUC")

            model_names = [m["model"] for m in tab_res["models"] if m["model"] in details_map]
            selected_model = st.selectbox("Select model for detailed diagnostics", model_names, key="clf_diag_model")
            det = details_map.get(selected_model, {})
            classes = det.get("classes", [])
            cm = det.get("confusion_matrix")

            col_cm, col_roc = st.columns(2)
            with col_cm:
                if cm:
                    fig_cm = px.imshow(
                        cm,
                        x=classes or None,
                        y=classes or None,
                        text_auto=True,
                        color_continuous_scale="Blues",
                        title=f"Confusion Matrix — {selected_model}",
                        labels={"x": "Predicted", "y": "Actual", "color": "Count"},
                    )
                    fig_cm.update_layout(height=400)
                    st.plotly_chart(fig_cm, use_container_width=True)
                else:
                    st.info("Confusion matrix not saved for this model.")

            with col_roc:
                roc = det.get("roc")
                if roc and "fpr" in roc and "tpr" in roc:
                    auc_val = roc.get("auc")
                    fig_roc = go.Figure()
                    fig_roc.add_trace(
                        go.Scatter(
                            x=roc["fpr"],
                            y=roc["tpr"],
                            mode="lines",
                            name=f"{selected_model} (AUC={auc_val:.4f})" if auc_val is not None else selected_model,
                        )
                    )
                    fig_roc.add_trace(
                        go.Scatter(
                            x=[0, 1],
                            y=[0, 1],
                            mode="lines",
                            name="Random Baseline",
                            line={"dash": "dash"},
                        )
                    )
                    fig_roc.update_layout(
                        title="ROC Curve (Binary Classification)",
                        xaxis_title="False Positive Rate",
                        yaxis_title="True Positive Rate",
                        height=400,
                    )
                    st.plotly_chart(fig_roc, use_container_width=True)
                else:
                    auc_row = tdf.loc[tdf["model"] == selected_model, "ROC-AUC"]
                    if not auc_row.empty and pd.notna(auc_row.iloc[0]):
                        st.metric("Weighted OvR ROC-AUC", f"{float(auc_row.iloc[0]):.4f}")
                    st.info("ROC curve plot is currently saved for binary classifiers; multiclass uses OvR weighted AUC.")

            # Precision / Recall summary across all models
            pr_cols = [c for c in ("Precision", "Recall", "F1", "ROC-AUC") if c in tdf.columns]
            if pr_cols:
                st.markdown("**Precision, Recall & AUC Across Models**")
                st.dataframe(tdf[["model"] + pr_cols], hide_index=True, use_container_width=True)