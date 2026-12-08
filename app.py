import io
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import cast

import chardet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages

from CDRPS.prediction_pipeline import (
    categorize_risk,
    load_artifacts,
    predict_delay_risk,
    prediction_confidence,
)
from CDRPS.shap_explain import explanation_text, top_contributors
from CDRPS.src.validation.schema_validator import run_validation
from CDRPS.src.ingestion.file_loader import (
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_COLUMNS,
    MAX_UPLOAD_ROWS,
    load_upload_bytes,
    validate_upload_bytes,
)
from CDRPS.src.preparation.risk_pipeline import RiskPipelineError, run_risk_pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="Construction Delay Survey Analytics", layout="wide")

logger = logging.getLogger("cdrps.app")
if not logger.handlers:
    logger.addHandler(logging.NullHandler())
logger.setLevel(logging.INFO)


def _log_event(level: int, event: str, **context) -> None:
    """Emit structured application logs without leaking sensitive payloads."""
    payload = {key: str(value) for key, value in context.items() if value is not None}
    logger.log(level, "%s | %s", event, payload)


def _sanitize_export_name(file_name: str) -> str:
    cleaned = "".join(ch for ch in file_name if ch.isalnum() or ch in {"-", "_", "."}).strip(".")
    return cleaned or "export"


def _require_model_files() -> None:
    required = [
        Path("CDRPS") / "models" / "model.pkl",
        Path("CDRPS") / "models" / "scaler.pkl",
        Path("CDRPS") / "models" / "feature_columns.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required model assets: {missing}")


def _auth_enabled() -> bool:
    return os.getenv("CDRPS_AUTH_ENABLED", "false").lower() in {"1", "true", "yes"}


def _locale_enabled() -> bool:
    return os.getenv("CDRPS_LOCALE_ENABLED", "false").lower() in {"1", "true", "yes"}


def _authorize_page(page_name: str) -> bool:
    if not _auth_enabled():
        return True

    role = st.session_state.get("user_role", "guest")
    page_access = {
        "admin": {"PCA Visualization", "Cluster Analysis", "Synthetic Composite Summary", "Raw Data"},
        "user": {"PCA Visualization", "Cluster Analysis", "Synthetic Composite Summary", "Raw Data"},
        "guest": {"PCA Visualization", "Cluster Analysis", "Synthetic Composite Summary", "Raw Data"},
    }

    allowed = page_access.get(role, page_access["guest"])
    return page_name in allowed

st.session_state.setdefault("shared_data_object", None)
st.session_state.setdefault("shared_prediction_results", None)
st.session_state.setdefault("shared_metadata", None)
st.session_state.setdefault("shared_shap_values", None)
st.session_state.setdefault("shared_charts", None)
st.session_state.setdefault("shared_filters", None)
st.session_state.setdefault("prediction_history", [])
st.session_state.setdefault("user_role", "guest")
st.session_state.setdefault("user_name", "guest")
st.session_state.setdefault("language", "en")
st.session_state.setdefault("region", "global")
st.session_state.setdefault("currency", "USD")
st.session_state.setdefault("risk_pipeline_metadata", None)


def _localization_context() -> dict[str, str]:
    return {
        "language": str(st.session_state.get("language", "en")),
        "region": str(st.session_state.get("region", "global")),
        "currency": str(st.session_state.get("currency", "USD")),
    }


def _localized_text(key: str, default: str) -> str:
    translations = {
        "en": {
            "dashboard_title": "Construction Delay Survey Analytics and Risk-Index Dashboard",
            "dashboard_caption": "Validation issues are shown immediately after upload.",
        },
        "es": {
            "dashboard_title": "Analítica de Encuestas de Retrasos en Construcción",
            "dashboard_caption": "Los problemas de validación se muestran inmediatamente después de cargar el archivo.",
        },
        "fr": {
            "dashboard_title": "Analyse des enquêtes sur les retards de construction",
            "dashboard_caption": "Les problèmes de validation sont affichés immédiatement après le chargement.",
        },
    }
    language = st.session_state.get("language", "en")
    return translations.get(language, {}).get(key, default)


def _localized_datetime(value: datetime | None = None) -> str:
    value = value or datetime.utcnow()
    return value.isoformat(timespec="seconds")


def _localized_currency(amount: float) -> str:
    currency = st.session_state.get("currency", "USD")
    return f"{currency} {amount:,.2f}"


def _localized_label(label: str) -> str:
    return f"{label} ({st.session_state.get('language', 'en')})"

if _auth_enabled():
    st.sidebar.markdown("### Access Control")
    st.session_state["user_name"] = st.sidebar.text_input("Username", value=st.session_state["user_name"])
    st.session_state["user_role"] = st.sidebar.selectbox("Role", ["guest", "user", "admin"], index=["guest", "user", "admin"].index(st.session_state.get("user_role", "guest")))

if _locale_enabled():
    st.sidebar.markdown("### Localization")
    st.session_state["language"] = st.sidebar.selectbox("Language", ["en", "es", "fr"], index=["en", "es", "fr"].index(st.session_state.get("language", "en")))
    st.session_state["region"] = st.sidebar.selectbox("Region", ["global", "americas", "europe", "apac"], index=["global", "americas", "europe", "apac"].index(st.session_state.get("region", "global")))
    st.session_state["currency"] = st.sidebar.selectbox("Currency", ["USD", "EUR", "GBP", "AED"], index=["USD", "EUR", "GBP", "AED"].index(st.session_state.get("currency", "USD")))


def detect_encoding(file_bytes):
    result = chardet.detect(file_bytes)
    return result.get("encoding") or "utf-8"


def load_uploaded_file(file_bytes, file_name, encoding):
    return load_upload_bytes(file_bytes, file_name, encoding)


def process_data(df):
    return run_risk_pipeline(df).df


def build_prediction_pdf(df_export: pd.DataFrame) -> bytes:
    """Build a compact PDF summary for prediction exports."""
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")

        preview = df_export.head(20)
        summary_lines = [
            "CDRPS Prediction Export Summary",
            f"Generated: {datetime.utcnow().isoformat()} UTC",
            f"Rows: {len(df_export)}",
            f"Columns: {', '.join(df_export.columns)}",
            "",
            "Top 20 Rows:",
            preview.to_string(index=False),
        ]

        ax.text(
            0.01,
            0.99,
            "\n".join(summary_lines),
            va="top",
            ha="left",
            fontsize=8,
            family="monospace",
            wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return buffer.getvalue()


def ensure_prediction_history_state():
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []


st.title(_localized_text("dashboard_title", "Construction Delay Survey Analytics"))
st.warning(
    "Survey analytics demo only: the Delay Risk Index is a synthetic composite of "
    "numeric survey columns, not a measured construction-delay outcome. There is "
    "no real label, calibrated probability, ground-truth validation, or forecast."
)
st.caption(
    "The unit of analysis is the uploaded respondent or record, not necessarily a "
    "construction project. Do not treat clusters or index values as verified project risk."
)
st.caption(_localized_text("dashboard_caption", "Validation issues are shown immediately after upload."))

uploaded_file = st.file_uploader("Upload CSV/Excel", type=["csv", "xlsx", "xls"])

required_columns_input = st.text_input(
    "Required columns (comma-separated, optional)",
    value="",
    help="Example: Respondent Number, Planned_Duration, Actual_Duration",
)

st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to:",
    [
        "PCA Visualization",
        "Cluster Analysis",
        "Synthetic Composite Summary",
        "Raw Data",
    ],
)

_log_event(logging.INFO, "page_selected", page=page, user=st.session_state.get("user_name"), role=st.session_state.get("user_role"))

if not _authorize_page(page):
    st.error("You do not have access to this page.")
    st.stop()

df = None

if uploaded_file is not None:
    encoding_choice = st.selectbox(
        "Select file encoding",
        ["auto-detect", "utf-8", "latin1", "ISO-8859-1", "cp1252"],
    )

    try:
        file_bytes = uploaded_file.getvalue()
        validate_upload_bytes(file_bytes, uploaded_file.name)
        encoding = detect_encoding(file_bytes) if encoding_choice == "auto-detect" else encoding_choice
        required_columns = [
            col.strip() for col in required_columns_input.split(",") if col.strip()
        ]

        with st.spinner("Reading file..."):
            df_raw = load_uploaded_file(file_bytes, uploaded_file.name, encoding)
        _log_event(logging.INFO, "file_loaded", file_name=uploaded_file.name, rows=len(df_raw), columns=len(df_raw.columns))

        with st.spinner("Running validation..."):
            validation_results = run_validation(
                df_raw,
                required_columns=required_columns,
            )

        with st.expander("Validation Summary", expanded=True):
            st.write(f"Rows: {df_raw.shape[0]}, Columns: {df_raw.shape[1]}")

            missing_columns = validation_results.get("missing_columns", [])
            if missing_columns:
                st.error("Missing required columns detected")
                st.write(missing_columns)
            else:
                st.success("No required-column violations found.")

            missing_values_summary = validation_results.get("missing_values_summary", {})
            if missing_values_summary:
                st.warning("Missing values detected")
                st.dataframe(
                    pd.DataFrame(
                        list(missing_values_summary.items()),
                        columns=["Column", "Missing Count"],
                    )
                )
            else:
                st.success("No missing values detected.")

            inconsistencies = validation_results.get("inconsistencies", {})
            if inconsistencies:
                st.warning("Inconsistencies detected")
                st.json(inconsistencies)
            else:
                st.success("No inconsistencies detected.")

            invalid_types = validation_results.get("invalid_types", {})
            if invalid_types:
                st.warning("Invalid data types detected")
                st.json(invalid_types)

        if validation_results.get("has_critical_issues"):
            st.error("Critical validation issues found. Please fix the file before processing.")
            st.stop()

        df = df_raw.copy()

        sampled = df.shape[0] > MAX_UPLOAD_ROWS
        if sampled:
            df = df.sample(MAX_UPLOAD_ROWS, random_state=42)
            st.warning(
                f"Sample used: only {MAX_UPLOAD_ROWS:,} of {df_raw.shape[0]:,} rows "
                "were analyzed. Results do not cover the full uploaded file."
            )

        with st.spinner("Processing data..."):
            pipeline_result = run_risk_pipeline(df)
            df = pipeline_result.df
            st.session_state["risk_pipeline_metadata"] = {
                "analyzed_rows": len(df),
                "source_rows": df_raw.shape[0],
                "sampled": sampled,
                "included_columns": pipeline_result.included_columns,
                "excluded_columns": pipeline_result.excluded_columns,
                "all_missing_columns": pipeline_result.all_missing_columns,
                "constant_columns": pipeline_result.constant_columns,
                "pca_explained_variance_ratio": pipeline_result.pca_explained_variance_ratio,
                "pca_cumulative_variance": pipeline_result.pca_cumulative_variance,
                "cluster_selection": pipeline_result.cluster_k_selection,
                "synthetic_composite": True,
            }
        _log_event(logging.INFO, "data_processed", rows=len(df), columns=len(df.columns))

        st.success("File uploaded. Survey analysis completed.")
        pca_meta = st.session_state["risk_pipeline_metadata"]
        st.caption(
            f"PCA variance: {pca_meta['pca_cumulative_variance']:.1%} cumulative "
            f"(PC1 {pca_meta['pca_explained_variance_ratio'][0]:.1%}"
            + (
                f", PC2 {pca_meta['pca_explained_variance_ratio'][1]:.1%}"
                if len(pca_meta["pca_explained_variance_ratio"]) > 1
                else ""
            )
            + "). PCA and clusters are descriptive, not validated project risk."
        )

    except Exception as exc:
        st.error(f"❌ Failed to read CSV or process data: {exc}")
        st.stop()

if df is None:
    st.info("📁 Please upload a CSV or Excel file to get started.")

elif page == "PCA Visualization":
    st.subheader("PCA Scatter Plot")
    st.caption("Two PCA components reduce the included numeric survey columns. These axes are descriptive and do not measure construction delay.")
    fig = px.scatter(
        df,
        x="PC1",
        y="PC2",
        color="Cluster",
        title="PCA Scatter Plot (PC1 vs PC2)",
        hover_data=df.columns,
    )
    st.plotly_chart(fig, use_container_width=True)

elif page == "Cluster Analysis":
    st.subheader("Cluster Profiles")
    st.caption("Cluster labels are descriptive groupings selected by silhouette/KMeans diagnostics. They are not objective risk categories.")
    cluster_profiles = df.groupby("Cluster").mean(numeric_only=True)
    fig = px.imshow(
        cluster_profiles,
        aspect="auto",
        color_continuous_scale="RdBu",
        title="Cluster Profiles Heatmap",
    )
    st.plotly_chart(fig, use_container_width=True)

elif page == "Synthetic Composite Summary":
    st.subheader("Synthetic Composite Summary")
    st.caption(
        "Formula: for each retained numeric column j, z_ij=(x_ij-min_j)/(max_j-min_j) "
        "after mean imputing missing values; Delay_Risk_Index_i=mean_j(z_ij). "
        "Minima/maxima come from this analyzed upload (or its sample), so values are dataset-relative. "
        "This is a 0-1 synthetic composite, not a probability or measured construction-delay outcome."
    )
    st.caption(
        "The formula assumes higher values indicate higher reported delay pressure. "
        "Identifier and demographic columns are excluded. It has not been validated against ground truth."
    )
    fig = px.histogram(
        df,
        x="Delay_Risk_Index",
        nbins=20,
        marginal="box",
        title="Distribution of Delay Risk Index",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top 20 Composite Scores")
    st.dataframe(df.sort_values("Delay_Risk_Index", ascending=False).head(20))

elif page == "Raw Data":
    st.subheader("Uploaded Dataset")
    st.dataframe(df)

elif page == "__legacy_predictions_disabled__":
    st.subheader("Legacy Reconstruction Page Disabled")
    ensure_prediction_history_state()
    st.markdown("### Predictions Table")
    st.caption("Reconstruction history is captured from the Composite Reconstruction Demo page.")

    history_df = pd.DataFrame(st.session_state["prediction_history"])
    if history_df.empty:
        st.info("No predictions yet. Run at least one prediction to populate this table.")
    else:
        st.markdown("#### Sort and Filter Controls")
        all_columns = history_df.columns.tolist()

        c1, c2, c3 = st.columns([2, 1, 2])
        sort_column = c1.selectbox("Sort by", all_columns, index=0)
        sort_ascending = c2.checkbox("Ascending", value=False)
        search_query = c3.text_input("Search", value="", placeholder="Type to search")

        filter_cols = st.columns([2, 2, 2])
        category_options = sorted(history_df["risk_category"].dropna().unique().tolist()) if "risk_category" in history_df.columns else []
        selected_categories = filter_cols[0].multiselect(
            "Risk Category Filter",
            options=category_options,
            default=category_options,
        )

        selected_columns = filter_cols[1].multiselect(
            "Visible Columns",
            options=all_columns,
            default=all_columns,
        )
        page_size = int(filter_cols[2].selectbox("Rows per page", options=[5, 10, 20, 50], index=1))

        filtered_df = history_df.copy()
        if selected_categories and "risk_category" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["risk_category"].isin(selected_categories)]

        if search_query.strip():
            term = search_query.strip().lower()
            mask = filtered_df.astype(str).apply(lambda col: col.str.lower().str.contains(term, na=False))
            filtered_df = filtered_df[mask.any(axis=1)]

        filtered_df = filtered_df.sort_values(by=sort_column, ascending=sort_ascending)

        if not selected_columns:
            selected_columns = all_columns

        filtered_display = filtered_df[selected_columns]
        total_rows = len(filtered_display)
        total_pages = max(1, int(np.ceil(total_rows / page_size)))
        page_number = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)

        start_idx = (int(page_number) - 1) * page_size
        end_idx = start_idx + page_size
        page_df = filtered_display.iloc[start_idx:end_idx]

        st.caption(f"Showing {len(page_df)} of {total_rows} filtered rows.")
        st.dataframe(page_df, use_container_width=True)

        st.markdown("#### Export and Download Interface")
        csv_bytes = filtered_display.to_csv(index=False).encode("utf-8")

        excel_buffer = io.BytesIO()
        filtered_display.to_excel(excel_buffer, index=False)
        excel_bytes = excel_buffer.getvalue()

        pdf_bytes = build_prediction_pdf(filtered_display)

        e1, e2, e3 = st.columns(3)
        e1.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name="predictions_export.csv",
            mime="text/csv",
            use_container_width=True,
        )
        e2.download_button(
            "Download Excel",
            data=excel_bytes,
            file_name="predictions_export.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        e3.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name="predictions_export.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        st.session_state["shared_filters"] = {
            "sort_column": sort_column,
            "sort_ascending": sort_ascending,
            "search_query": search_query,
            "selected_categories": selected_categories,
            "selected_columns": selected_columns,
            "page_size": page_size,
            "page_number": int(page_number),
        }
        st.session_state["shared_data_object"] = filtered_display

elif page == "Visual Insights":
    st.subheader("Visual Insights")

    visual_insights_ui = st.container()
    with visual_insights_ui:
        st.markdown("### Visual Insights Summary")
        risk_distribution_chart_slot = st.empty()
        factor_impact_chart_slot = st.empty()
        additional_visual_summaries_slot = st.empty()

    with risk_distribution_chart_slot.container():
        fig_risk = px.histogram(
            df,
            x="Delay_Risk_Index",
            nbins=24,
            title="Risk Distribution",
            marginal="box",
            color_discrete_sequence=["#E76F51"],
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with factor_impact_chart_slot.container():
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        excluded_cols = {"Delay_Risk_Index", "PC1", "PC2", "Cluster"}
        candidate_cols = [c for c in numeric_cols if c not in excluded_cols]

        if candidate_cols:
            impact_df = (
                df[candidate_cols]
                .std(numeric_only=True)
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            impact_df.columns = ["Feature", "Impact Score"]

            fig_impact = px.bar(
                impact_df,
                x="Impact Score",
                y="Feature",
                orientation="h",
                title="Top Factor Impact Proxy (Std Dev)",
                color="Impact Score",
                color_continuous_scale="Tealgrn",
            )
            fig_impact.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_impact, use_container_width=True)
        else:
            st.info("No numeric factor columns available for impact chart.")

        kan78_factor_impact_chart_ui = st.container()
        with kan78_factor_impact_chart_ui:
            st.markdown("#### KAN-78 Factor Impact Chart UI")
            factor_impact_chart_title_slot = st.empty()
            factor_impact_chart_function_call_slot = st.empty()
            factor_impact_chart_render_slot = st.empty()
            factor_impact_chart_description_slot = st.empty()

    with additional_visual_summaries_slot.container():
        st.markdown("#### Additional Visual Summaries")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Average Risk", f"{df['Delay_Risk_Index'].mean():.2f}")
        col_b.metric("Median Risk", f"{df['Delay_Risk_Index'].median():.2f}")
        col_c.caption("Threshold-based high-risk counts are intentionally disabled.")

    visual_insights_pipeline_slot = st.container()
    with visual_insights_pipeline_slot:
        st.markdown("#### Visual Insights Pipeline Placeholders")
        visual_backend_data_loader_slot = st.empty()
        visual_chart_data_binding_slot = st.empty()
        visual_insights_generation_slot = st.empty()
        visual_components_update_slot = st.empty()

    kan57_risk_distribution_ui = st.container()
    with kan57_risk_distribution_ui:
        st.markdown("### KAN-57 Risk Distribution Charts")
        predicted_risk_distribution_slot = st.empty()
        risk_histogram_or_density_slot = st.empty()
        color_coded_risk_band_slot = st.empty()

        kan77_risk_distribution_chart_ui = st.container()
        with kan77_risk_distribution_chart_ui:
            st.markdown("#### KAN-77 Risk Distribution Chart UI")
            risk_distribution_chart_title_slot = st.empty()
            risk_distribution_chart_function_call_slot = st.empty()
            risk_distribution_chart_render_slot = st.empty()
            risk_distribution_chart_description_slot = st.empty()

elif page == "__legacy_shap_disabled__":
    st.subheader("Legacy Reconstruction Attribution Page Disabled")
    top5 = st.session_state.get("shared_shap_values")
    if top5 is None or len(top5) == 0:
        st.info("Run a prediction first to view SHAP visualizations.")
    else:
        st.markdown("### SHAP Summary")
        st.dataframe(top5, use_container_width=True)

        shap_chart_df = top5.copy()
        shap_chart_df["Abs Impact"] = shap_chart_df["SHAP Value"].abs()

        fig_shap = px.bar(
            shap_chart_df.sort_values("Abs Impact", ascending=True),
            x="Abs Impact",
            y="Feature",
            orientation="h",
            title="SHAP Feature Impact (Absolute)",
            color="SHAP Value",
            color_continuous_scale="RdBu",
        )
        st.plotly_chart(fig_shap, use_container_width=True)
        st.caption("Force and dependence plots can be added in a later SHAP-specific enhancement.")

elif page == "Metadata Visualizations":
    st.subheader("Metadata Visualizations")
    metadata = st.session_state.get("shared_metadata")
    if metadata is None:
        st.info("Run a prediction first to view metadata visualizations.")
    else:
        st.markdown("### Metadata Overview")
        st.json(metadata)

        metrics = metadata.get("metrics", {})
        valid_metrics = {k: v for k, v in metrics.items() if isinstance(v, (float, int))}
        if valid_metrics:
            metric_df = pd.DataFrame(
                {"Metric": list(valid_metrics.keys()), "Value": list(valid_metrics.values())}
            )
            fig_meta = px.bar(metric_df, x="Metric", y="Value", title="Model Metrics")
            st.plotly_chart(fig_meta, use_container_width=True)

elif page == "__legacy_risk_summary_disabled__":
    st.subheader("Legacy Risk Summary Page Disabled")
    ensure_prediction_history_state()
    history_df = pd.DataFrame(st.session_state["prediction_history"])
    if history_df.empty:
        st.info("Run predictions first to build risk summary visualizations.")
    else:
        st.markdown("### Risk Summary")
        s1, s2, s3 = st.columns(3)
        s1.metric("Total Predictions", len(history_df))
        s2.metric("Average Score", f"{history_df['risk_score'].mean():.2f}")
        s3.metric("Illustrative High-Composite Count", int((history_df["risk_category"] == "Illustrative High Synthetic Composite").sum()))

        trend_df = history_df.reset_index().rename(columns={"index": "Run"})
        fig_trend = px.line(trend_df, x="Run", y="risk_score", title="Risk Score Trend")
        st.plotly_chart(fig_trend, use_container_width=True)
        st.caption("Insight: use this trend to monitor whether risk signals are worsening or improving.")

elif page == "__legacy_category_disabled__":
    st.subheader("Legacy Category Page Disabled")
    ensure_prediction_history_state()
    history_df = pd.DataFrame(st.session_state["prediction_history"])
    if history_df.empty:
        st.info("Run predictions first to view category visualizations.")
    else:
        cat_counts = history_df["risk_category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]

        fig_cat_bar = px.bar(cat_counts, x="Category", y="Count", title="Risk Category Distribution")
        st.plotly_chart(fig_cat_bar, use_container_width=True)

        fig_cat_pie = px.pie(cat_counts, names="Category", values="Count", title="Category Share")
        st.plotly_chart(fig_cat_pie, use_container_width=True)
        st.caption("Insight: category balance helps prioritize mitigation resources.")

elif page == "__legacy_distribution_disabled__":
    st.subheader("Legacy Distribution Page Disabled")
    ensure_prediction_history_state()
    history_df = pd.DataFrame(st.session_state["prediction_history"])
    if history_df.empty:
        st.info("Run predictions first to view distribution visualizations.")
    else:
        fig_hist = px.histogram(history_df, x="risk_score", nbins=15, title="Risk Score Histogram")
        st.plotly_chart(fig_hist, use_container_width=True)

        fig_density = px.density_contour(history_df, x="risk_score", y="confidence")
        fig_density.update_layout(title="Risk Score vs Confidence Density")
        st.plotly_chart(fig_density, use_container_width=True)

elif page == "__legacy_factor_impact_disabled__":
    st.subheader("Legacy Factor Attribution Page Disabled")
    top5 = st.session_state.get("shared_shap_values")
    if top5 is None or len(top5) == 0:
        st.info("Run a prediction first to view factor impact visualizations.")
    else:
        impact_df = top5.copy()
        impact_df["Abs Impact"] = impact_df["SHAP Value"].abs()
        fig_factor = px.bar(
            impact_df.sort_values("Abs Impact", ascending=True),
            x="Abs Impact",
            y="Feature",
            orientation="h",
            title="Factor Impact and Contribution Breakdown",
            color="Abs Impact",
            color_continuous_scale="OrRd",
        )
        st.plotly_chart(fig_factor, use_container_width=True)
        st.dataframe(impact_df[["Feature", "SHAP Value", "Abs Impact"]], use_container_width=True)

elif page == "__disabled_historical_reconstruction__":
    st.subheader("Historical Reconstruction Disabled")
    st.warning(
        "This page reconstructs the packaged synthetic composite with a RandomForest "
        "model. It is an illustrative component-attribution demonstration, not a "
        "construction-delay forecast, calibrated confidence score, or ground-truth validation."
    )
    ensure_prediction_history_state()

    if df is None:
        st.error("Please upload and process a dataset before running the reconstruction demonstration.")
        st.stop()
    assert df is not None
    prediction_df = cast(pd.DataFrame, df)

    try:
        load_artifacts()
    except Exception as exc:
        st.error(f"Failed to load prediction artifacts: {exc}")
        st.stop()

    numeric_cols = prediction_df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if "Delay_Risk_Index" in numeric_cols:
        numeric_cols.remove("Delay_Risk_Index")

    user_inputs = {}
    cols = st.columns(2)

    for i, col_name in enumerate(numeric_cols):
        with cols[i % 2]:
            default_val = (
                float(prediction_df[col_name].mean()) if col_name in prediction_df.columns else 0.0
            )
            user_inputs[col_name] = st.number_input(
                col_name,
                value=default_val,
            )

    if st.button("Run Composite Reconstruction"):
        backend_pipeline_ui = st.container()
        with backend_pipeline_ui:
            st.markdown("### Integration Pipeline Placeholders")
            backend_prediction_call_slot = st.empty()
            prediction_result_store_slot = st.empty()
            shap_pipeline_call_slot = st.empty()
            shap_values_store_slot = st.empty()
            shap_chart_reference_slot = st.empty()
            shap_explanation_display_slot = st.empty()
            metadata_extraction_call_slot = st.empty()
            metadata_store_slot = st.empty()
            metadata_display_slot = st.empty()
            risk_summary_call_slot = st.empty()
            risk_summary_output_store_slot = st.empty()
            risk_summary_display_slot = st.empty()
            risk_category_call_slot = st.empty()
            risk_category_output_store_slot = st.empty()
            risk_category_display_slot = st.empty()
            risk_distribution_call_slot = st.empty()
            risk_distribution_output_store_slot = st.empty()
            risk_distribution_chart_display_slot = st.empty()
            factor_impact_call_slot = st.empty()
            factor_impact_output_store_slot = st.empty()
            factor_impact_chart_display_slot = st.empty()

        result_display = st.container()
        with result_display:
            st.markdown("### Reconstruction Result")
            risk_score_slot = st.empty()
            risk_category_slot = st.empty()

        risk_summary_ui = st.container()
        with risk_summary_ui:
            st.markdown("### Risk Summary UI")
            risk_summary_score_slot = st.empty()
            risk_summary_category_slot = st.empty()
            risk_summary_confidence_slot = st.empty()
            risk_summary_factors_slot = st.empty()
            risk_summary_indicator_slot = st.empty()

        contributors_ui = st.container()
        with contributors_ui:
            st.markdown("### Top Contributing Factors")
            contributors_list_slot = st.empty()
            contributors_shap_values_slot = st.empty()
            contributors_visual_slot = st.empty()

        try:
            with st.spinner("Reconstructing composite score..."):
                logger.info("Running prediction pipeline")
                score = predict_delay_risk(user_inputs)
                category = categorize_risk(score)
                confidence = prediction_confidence(user_inputs)
                top5 = top_contributors(user_inputs, top_n=5)
        except Exception as exc:
            logger.exception("Prediction flow failed")
            st.error(f"Prediction flow failed: {exc}")
            st.stop()

        risk_score_slot.success(f"Reconstructed Composite: **{score:.2f}**")
        risk_category_slot.info(f"Synthetic composite label: **{category}**")

        with risk_summary_score_slot.container():
            st.metric("Synthetic Composite Reconstruction", f"{score:.2f}")

        with risk_summary_category_slot.container():
            st.metric("Illustrative Threshold Label", category)

        with risk_summary_confidence_slot.container():
            st.metric("Model Agreement Demonstration (not probability)", f"{confidence:.2f}")

        badge_color = "#2A9D8F"
        if category == "Illustrative Medium Synthetic Composite":
            badge_color = "#E9C46A"
        elif category == "Illustrative High Synthetic Composite":
            badge_color = "#E76F51"

        with risk_summary_indicator_slot.container():
            st.markdown(
                (
                    "<div style='padding:0.6rem 0.8rem;border-radius:0.5rem;"
                    f"background:{badge_color};color:#111;font-weight:700;width:fit-content;'>"
                    f"Illustrative Composite Label: {category}</div>"
                ),
                unsafe_allow_html=True,
            )

        with risk_summary_factors_slot.container():
            st.markdown("Top factors are listed in the section below.")

        st.subheader("Top 5 Reconstruction Component Attributions")
        with contributors_list_slot.container():
            st.dataframe(top5, use_container_width=True)

        with contributors_shap_values_slot.container():
            for _, row in top5.iterrows():
                feat = row["Feature"]
                val = row["SHAP Value"]
                st.write(f"- **{feat.replace('_', ' ')}** -> reconstruction component attribution: {val:.4f}")

        with contributors_visual_slot.container():
            top5_chart = top5.copy()
            top5_chart["Abs Impact"] = top5_chart["SHAP Value"].abs()
            fig_top5 = px.bar(
                top5_chart.sort_values("Abs Impact", ascending=True),
                x="Abs Impact",
                y="Feature",
                orientation="h",
                title="Top Reconstruction Component Attributions",
                color="Abs Impact",
                color_continuous_scale="OrRd",
            )
            st.plotly_chart(fig_top5, use_container_width=True)

        st.markdown("### Reconstruction Attribution Summary")
        contributor_pairs = list(top5[["Feature", "SHAP Value"]].itertuples(index=False, name=None))
        st.info(explanation_text(contributor_pairs))

        st.markdown("### Reconstruction Feature Importance")
        model, scaler, feature_columns = load_artifacts()

        background_df = prediction_df.reindex(columns=feature_columns).copy()
        background_df = background_df.apply(pd.to_numeric, errors="coerce")
        background_df = background_df.fillna(background_df.mean(numeric_only=True)).fillna(0.0)
        background_df = background_df.sample(min(200, len(background_df)), random_state=42)

        explainer = shap.TreeExplainer(model)
        shap_vals_bg = explainer.shap_values(background_df)
        if isinstance(shap_vals_bg, list):
            shap_vals_bg = shap_vals_bg[0]

        fig2, _ = plt.subplots()
        shap.summary_plot(shap_vals_bg, background_df, show=False)
        st.pyplot(fig2)
        plt.close(fig2)

        metadata = {
            "model_type": type(model).__name__,
            "n_estimators": getattr(model, "n_estimators", None),
            "trained_on_rows": int(len(prediction_df)),
            "trained_on_features": feature_columns,
            "status": "Historical synthetic-target reconstruction; disabled in navigation.",
        }
        st.markdown("### Reconstruction Model Metadata")
        st.json(metadata)

        prediction_result = {
            "timestamp": datetime.utcnow().isoformat(),
            "risk_score": float(score),
            "risk_category": category,
            "confidence": float(confidence),
            "top_factor": str(top5.iloc[0]["Feature"]) if not top5.empty else None,
            "top_factor_shap": float(top5.iloc[0]["SHAP Value"]) if not top5.empty else None,
        }

        st.session_state["prediction_history"].append(prediction_result)
        st.session_state["shared_prediction_results"] = prediction_result
        st.session_state["shared_shap_values"] = top5
        st.session_state["shared_metadata"] = metadata
        st.session_state["shared_data_object"] = prediction_df
        st.session_state["shared_charts"] = {
            "top_factor_impact": top5[["Feature", "SHAP Value"]].to_dict("records") if not top5.empty else []
        }

        backend_prediction_call_slot.success("Prediction function call completed.")
        prediction_result_store_slot.info("Prediction result stored in shared session state.")
        shap_pipeline_call_slot.success("SHAP pipeline call completed.")
        shap_values_store_slot.info("SHAP values stored in shared session state.")
        shap_chart_reference_slot.info("SHAP chart data reference prepared.")
        shap_explanation_display_slot.info("SHAP explanation text prepared for display.")
        metadata_extraction_call_slot.success("Metadata extraction completed.")
        metadata_store_slot.info("Metadata stored in shared session state.")
        metadata_display_slot.info("Metadata display updated in UI.")
        risk_summary_call_slot.success("Risk summary pipeline completed.")
        risk_summary_output_store_slot.info("Risk summary output stored.")
        risk_summary_display_slot.info("Risk summary UI updated.")
        risk_category_call_slot.success("Risk category pipeline completed.")
        risk_category_output_store_slot.info("Risk category output stored.")
        risk_category_display_slot.info("Risk category UI updated.")
        risk_distribution_call_slot.success("Risk distribution pipeline completed.")
        risk_distribution_output_store_slot.info("Risk distribution output stored.")
        risk_distribution_chart_display_slot.info("Risk distribution chart references updated.")
        factor_impact_call_slot.success("Factor impact pipeline completed.")
        factor_impact_output_store_slot.info("Factor impact output stored.")
        factor_impact_chart_display_slot.info("Factor impact chart references updated.")