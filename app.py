"""
app.py - Person 5
-----------------
Main entry point for the Dynamic Data Analysis, Machine Learning & Session
Recommendation Streamlit Application. Works on ANY uploaded dataset as well
as the default YooChoose session datasets.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from pages._helpers import (
    PROCESSED_DIR,
    PROJECT_DIR,
    detect_column_roles,
    get_active_workspace,
    get_available_datasets,
    load_entry_dataframe,
    load_sessionrec_module,
    pipeline_status,
    read_json_safe,
    set_active_workspace,
)

UPLOAD_DIR = PROJECT_DIR / "data" / "raw" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="Dynamic Data Analysis & Recommendation System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _enter_with_file(saved_path: Path, dataset_type: str = "generic") -> None:
    """Register a file on disk as the active dataset and enter the app."""
    from pages._helpers import WORKSPACES_ROOT, slugify
    from src.data_loader import load_dataset

    preview_loaded = load_dataset(
        saved_path, nrows=10_000, dataset_type=None if dataset_type == "generic" else dataset_type
    )
    if preview_loaded.empty:
        st.error("The selected dataset has no rows.")
        return
    st.session_state.update(
        data=preview_loaded.copy(deep=True),
        dataset_type=dataset_type,
        data_is_preview=True,
        dataset_source_path=str(saved_path.resolve()),
        dataset_source_name=saved_path.name,
        dataset_source_is_full=True,
        app_entered=True,
    )
    set_active_workspace(WORKSPACES_ROOT / slugify(saved_path.name))
    for k in ("dynamic_profile", "dynamic_clean_result", "dynamic_after_profile", "_dynamic_source_key"):
        st.session_state.pop(k, None)
    st.rerun()


def render_landing_gate() -> None:
    """Dark, distraction-free landing page for uploading any dataset before entering the app."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #05070B !important;
            color: #F8FAFC !important;
        }
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background-color: #05070B !important;
        }
        .landing-title {
            font-size: 2.3rem;
            font-weight: 800;
            color: #FFFFFF;
            text-align: center;
            margin-top: 3.5rem;
            margin-bottom: 0.5rem;
        }
        .landing-sub {
            font-size: 1rem;
            color: #94A3B8;
            text-align: center;
            margin-bottom: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        st.markdown('<div class="landing-title">📊 Data Mining & Recommendation Studio</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="landing-sub">Upload any CSV, TSV, TXT, DAT, or Excel dataset to enter the workspace.</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            up_file = st.file_uploader(
                "Upload Any Dataset",
                type=["csv", "tsv", "txt", "dat", "xlsx", "xls"],
                key="landing_uploader",
            )
            if st.button(
                "Upload & Enter App →",
                type="primary",
                use_container_width=True,
                disabled=(up_file is None),
                key="landing_enter_upload",
            ):
                try:
                    from src.data_loader import load_dataset
                    from pages._helpers import WORKSPACES_ROOT, slugify

                    file_bytes = up_file.getvalue()
                    safe_name = Path(up_file.name).name
                    digest = hashlib.sha256(file_bytes).hexdigest()[:12]
                    saved_path = UPLOAD_DIR / f"{Path(safe_name).stem}-{digest}{Path(safe_name).suffix}"
                    saved_path.write_bytes(file_bytes)

                    preview_loaded = load_dataset(saved_path, nrows=10_000, dataset_type=None)
                    if preview_loaded.empty:
                        st.error("The uploaded dataset has no rows.")
                    else:
                        ws_path = WORKSPACES_ROOT / slugify(saved_path.name)
                        st.session_state.update(
                            data=preview_loaded.copy(deep=True),
                            dataset_type="generic",
                            data_is_preview=True,
                            dataset_source_path=str(saved_path.resolve()),
                            dataset_source_name=saved_path.name,
                            dataset_source_is_full=True,
                            app_entered=True,
                        )
                        set_active_workspace(ws_path)
                        for k in ("dynamic_profile", "dynamic_clean_result", "dynamic_after_profile", "_dynamic_source_key"):
                            st.session_state.pop(k, None)
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not load uploaded file: {exc}")

        previous = sorted(
            [p for p in UPLOAD_DIR.iterdir() if p.suffix.lower() in {".csv", ".tsv", ".txt", ".dat", ".xlsx", ".xls"}],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if previous:
            st.markdown("<div class='landing-sub' style='margin:1rem 0 0.3rem'>or continue with a previous upload</div>", unsafe_allow_html=True)
            prev_name = st.selectbox("Previously uploaded datasets", [p.name for p in previous], key="landing_prev")
            if st.button("Open Selected Dataset →", use_container_width=True, key="landing_enter_prev"):
                try:
                    _enter_with_file(UPLOAD_DIR / prev_name)
                except Exception as exc:
                    st.error(f"Could not open dataset: {exc}")


def render_dashboard() -> None:
    """Render a dynamic executive Dashboard adapting to any active dataset."""
    st.title("📊 Dynamic Data Analysis & Recommendation Dashboard")
    st.caption(
        "Works with any dataset. Follow the 8-stage workflow from the sidebar: 1. Dashboard → 2. Data Explorer → "
        "3. Data Cleaning → 4. EDA → 5. Visualization → 6. Preprocessing → "
        "7. Machine Learning (Training, Comparison & Recommendation) → 8. Export & Download."
    )

    datasets = get_available_datasets()
    if not datasets:
        st.warning("No datasets detected yet. Go to **Data Explorer** to load a sample or upload any dataset.")
        st.page_link("pages/Data_Explorer.py", label="🔍 Open Data Explorer", use_container_width=True)
        return

    labels = list(datasets.keys())
    selected_label = st.selectbox("Active Dataset", labels, key="dashboard_active_dataset")
    entry = datasets[selected_label]
    set_active_workspace(entry["workspace"])
    ws_dir, _ = get_active_workspace()

    try:
        df_preview = load_entry_dataframe(entry, nrows=100_000)
    except Exception as exc:
        st.error(f"Could not load `{selected_label}`: {exc}")
        return

    roles = detect_column_roles(df_preview)
    pre = read_json_safe(ws_dir / "preprocessing_summary.json")
    comp = read_json_safe(ws_dir / "model_comparison.json")
    tab_ml = read_json_safe(ws_dir / "tabular_ml_results.json")

    is_session_ready = bool(roles["session_guess"] and roles["item_guess"] and roles["time_guess"])

    # ------------------------------------------------------------------
    # 1. Dynamic KPIs
    # ------------------------------------------------------------------
    st.subheader("1. Key Performance Indicators (KPIs)")
    total_cells = max(1, df_preview.shape[0] * df_preview.shape[1])
    missing_pct = df_preview.isna().sum().sum() / total_cells * 100
    dup_rows = int(df_preview.duplicated().sum())
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Rows (loaded)", f"{len(df_preview):,}")
    k2.metric("Columns", f"{df_preview.shape[1]:,}")
    k3.metric("Numeric / Categorical", f"{len(roles['numeric'])} / {len(roles['categorical'])}")
    k4.metric("Missing Cells", f"{missing_pct:.2f}%")
    k5.metric("Duplicate Rows", f"{dup_rows:,}")

    if is_session_ready and roles["session_guess"] != roles["item_guess"]:
        try:
            eda = load_sessionrec_module("eda")
            mapped = pd.DataFrame({
                "session_id": df_preview[roles["session_guess"]],
                "item_id": df_preview[roles["item_guess"]],
                "timestamp": df_preview[roles["time_guess"]],
            })
            kpis = eda.dataset_kpis(eda.prepare(mapped))
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Events (session view)", f"{kpis['Total events']:,}")
            s2.metric("Sessions", f"{kpis['Number of sessions']:,}")
            s3.metric("Unique Items", f"{kpis['Unique items']:,}")
            s4.metric("Avg Events / Session", f"{kpis['Avg events / session']}")
            st.caption(
                f"Session KPIs use auto-detected columns: session=`{roles['session_guess']}`, "
                f"item=`{roles['item_guess']}`, time=`{roles['time_guess']}` (adjust in Preprocessing)."
            )
        except Exception:
            pass

    # Modeling KPIs (either Session Recommendation or Tabular ML)
    if comp:
        best_model = comp.get("best_model", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Session Model", best_model.get("model", "N/A"))
        m2.metric("Best MRR@10", f"{best_model.get('MRR@10', 0):.4f}")
        m3.metric("Best Recall@10", f"{best_model.get('Recall@10', 0):.4f}")
        m4.metric("Rule Coverage (Test)", f"{comp.get('pattern_rule_coverage', 0) * 100:.1f}%")
    elif tab_ml and tab_ml.get("models"):
        best_row = tab_ml["models"][0]
        metric_name = [k for k in best_row if k != "model"][0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tabular Task", tab_ml.get("task_type", "").title())
        m2.metric("Target Column", tab_ml.get("target", "N/A"))
        m3.metric("Best Tabular Model", tab_ml.get("best_model", "N/A"))
        m4.metric(f"Best {metric_name}", f"{best_row[metric_name]:.4f}")

    st.divider()

    # ------------------------------------------------------------------
    # 2. Dynamic Dataset Overview
    # ------------------------------------------------------------------
    st.subheader("2. Dataset Overview")
    left_col, right_col = st.columns([1.2, 1.0])

    with left_col:
        if pre:
            split_df = pd.DataFrame([
                {"Split": "Train", "Sessions": pre.get("train_sessions", 0), "Events": pre.get("train_events", 0)},
                {"Split": "Validation", "Sessions": pre.get("val_sessions", 0), "Events": pre.get("val_events", 0)},
                {"Split": "Test", "Sessions": pre.get("test_sessions", 0), "Events": pre.get("test_events", 0)},
            ])
            fig_split = px.bar(
                split_df,
                x="Split",
                y=["Sessions", "Events"],
                barmode="group",
                text_auto=True,
                title="Active Workspace Temporal Split",
            )
            fig_split.update_layout(height=360)
            st.plotly_chart(fig_split, use_container_width=True)
        else:
            schema_df = pd.DataFrame([
                {
                    "Column": col,
                    "Dtype": str(df_preview[col].dtype),
                    "Missing": int(df_preview[col].isna().sum()),
                    "Unique": int(df_preview[col].nunique(dropna=True)),
                }
                for col in df_preview.columns
            ])
            fig_miss = px.bar(
                schema_df,
                x="Column",
                y="Unique",
                color="Missing",
                title="Dynamic Schema Overview (Unique & Missing Counts per Column)",
            )
            fig_miss.update_layout(height=360)
            st.plotly_chart(fig_miss, use_container_width=True)

    with right_col:
        st.markdown(f"**Workspace Folder:** `{ws_dir}`")
        st.write(
            f"**Detected Roles:** Numeric={len(roles['numeric'])}, "
            f"Categorical={len(roles['categorical'])}, Datetime={len(roles['datetime'])}"
        )
        if roles["session_guess"] or roles["item_guess"]:
            st.caption(
                f"Auto-detected session candidates -> Session: `{roles['session_guess']}`, "
                f"Item: `{roles['item_guess']}`, Time: `{roles['time_guess']}`"
            )
        dtype_df = pd.DataFrame({
            "Role": ["Numeric", "Categorical", "Datetime"],
            "Columns": [len(roles["numeric"]), len(roles["categorical"]), len(roles["datetime"])],
        })
        fig_roles = px.pie(dtype_df, names="Role", values="Columns", hole=0.5, title="Column Roles")
        fig_roles.update_layout(height=260, margin=dict(t=40, b=0))
        st.plotly_chart(fig_roles, use_container_width=True)
        st.dataframe(df_preview.head(8), use_container_width=True)

    st.divider()

    # ------------------------------------------------------------------
    # 3. Model Performance Overview
    # ------------------------------------------------------------------
    st.subheader("3. Model Performance Overview")
    if comp and comp.get("comparison"):
        comp_df = pd.DataFrame(comp["comparison"])
        c_left, c_right = st.columns([1.15, 1.0])
        with c_left:
            fig_comp = px.bar(
                comp_df,
                x="model",
                y=["Recall@10", "MRR@10"],
                barmode="group",
                text_auto=".4f",
                title="Session Recommendation Models (Test Set, K=10)",
            )
            fig_comp.update_layout(xaxis_tickangle=-15, height=380)
            st.plotly_chart(fig_comp, use_container_width=True)
        with c_right:
            display_df = comp_df.copy()
            for col in ("HitRate@10", "Recall@10", "MRR@10"):
                display_df[col] = display_df[col].map(lambda v: f"{v:.4f}")
            st.dataframe(display_df, hide_index=True, use_container_width=True)
    elif tab_ml and tab_ml.get("models"):
        tdf = pd.DataFrame(tab_ml["models"])
        st.dataframe(tdf, hide_index=True, use_container_width=True)
    else:
        st.info(
            "No models trained yet for this dataset workspace. Use **Preprocessing** and "
            "**ML & Mining Models** to train Session Recommendation or Tabular ML models."
        )

    st.divider()

    # ------------------------------------------------------------------
    # 4. Pipeline Navigation (8 Required Sections)
    # ------------------------------------------------------------------
    st.subheader("4. Quick Navigation")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.page_link("pages/Data_Explorer.py", label="2. 🔍 Data Explorer", use_container_width=True)
        st.page_link("pages/Data_Cleaning.py", label="3. 🧹 Data Cleaning", use_container_width=True)
    with q2:
        st.page_link("pages/EDA_Visualizations.py", label="4. 📈 Exploratory Data Analysis", use_container_width=True)
        st.page_link("pages/Visualization.py", label="5. 📊 Visualization", use_container_width=True)
    with q3:
        st.page_link("pages/Preprocessing.py", label="6. ⚙️ Data Preprocessing", use_container_width=True)
        st.page_link("pages/ML_Models.py", label="7. 🧠 Machine Learning", use_container_width=True)
    with q4:
        st.page_link("pages/Model_Comparison.py", label="🏆 Model Comparison", use_container_width=True)
        st.page_link("pages/Recommendation.py", label="🎯 Recommendation Engine", use_container_width=True)
        st.page_link("pages/Export_Reports.py", label="8. 📥 Export & Download", use_container_width=True)


# ------------------------------------------------------------------
# Entry Gate: Dark Dataset Selection Screen before entering the app
# ------------------------------------------------------------------
if not st.session_state.get("app_entered", False):
    render_landing_gate()
    st.stop()

# ------------------------------------------------------------------
# Navigation & Sidebar Workspace Status (8 Sections)
# ------------------------------------------------------------------
pages = {
    "1 · Overview": [
        st.Page(render_dashboard, title="1. Dashboard", icon="📊", default=True),
    ],
    "2–3 · Data": [
        st.Page("pages/Data_Explorer.py", title="2. Data Explorer", icon="🔍"),
        st.Page("pages/Data_Cleaning.py", title="3. Data Cleaning", icon="🧹"),
    ],
    "4–6 · Analysis & Prep": [
        st.Page("pages/EDA_Visualizations.py", title="4. Exploratory Data Analysis", icon="📈"),
        st.Page("pages/Visualization.py", title="5. Visualization", icon="📊"),
        st.Page("pages/Preprocessing.py", title="6. Data Preprocessing", icon="⚙️"),
    ],
    "7 · Machine Learning": [
        st.Page("pages/ML_Models.py", title="7. Model Training", icon="🧠"),
        st.Page("pages/Model_Comparison.py", title="Model Comparison", icon="🏆"),
        st.Page("pages/Recommendation.py", title="Prediction / Recommendations", icon="🎯"),
    ],
    "8 · Export": [
        st.Page("pages/Export_Reports.py", title="8. Export & Download", icon="📥"),
    ],
}

ws_dir, mdl_dir = get_active_workspace()
with st.sidebar:
    if st.button("🔄 Switch Dataset", use_container_width=True):
        st.session_state["app_entered"] = False
        st.rerun()
    st.divider()
    st.markdown("### Active Workspace")
    st.caption(f"`{ws_dir.name}`")
    for name, ready in pipeline_status(ws_dir, mdl_dir).items():
        st.write(f"{'✅' if ready else '⚪'} {name}")
    if "dataset_source_name" in st.session_state:
        st.info(f"Explorer File: `{st.session_state['dataset_source_name']}`")

navigation = st.navigation(pages)
navigation.run()
