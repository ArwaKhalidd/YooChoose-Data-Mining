"""Page: Dynamic Model Comparison & Evaluation for Any Workspace (Person 4 & Person 5)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from pages._helpers import (
    get_active_workspace,
    get_available_datasets,
    read_json_safe,
    run_dynamic_evaluation,
    set_active_workspace,
)

st.title("🏆 Model Comparison & Evaluation")
st.caption(
    "Compare Session Recommendation models (Baselines, PrefixSpan, GRU, Rank-Fusion Ensemble) "
    "and/or Tabular ML models (Classification / Regression) for the active dataset workspace."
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
    chosen_ds = st.selectbox("Active Dataset Workspace", ws_labels, index=default_idx, key="comp_ws_selector")
    set_active_workspace(ws_options[chosen_ds])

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
        display_df = comp_df.copy()
        for col in ("HitRate@10", "Recall@10", "MRR@10"):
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
        st.info("No tabular ML evaluation found in this workspace yet. Train models in **ML & Mining Models -> Generic Tabular ML**.")
    else:
        st.subheader(f"{tab_res.get('task_type', '').title()} Models on Target `{tab_res.get('target')}`")
        st.success(f"Best Model: **{tab_res.get('best_model')}**")
        tdf = pd.DataFrame(tab_res["models"])
        st.dataframe(tdf, hide_index=True, use_container_width=True)
        metric_cols = [c for c in tdf.columns if c != "model"]
        st.plotly_chart(
            px.bar(tdf, x="model", y=metric_cols, barmode="group", text_auto=".4f", title="Tabular ML Metrics Comparison"),
            use_container_width=True,
        )
