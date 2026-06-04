from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

APP_TITLE = "Weather Prediction Project"
APP_SUBTITLE = (
    "Audit-to-forecast view of the retained models, strongest challengers, calibrated "
    "probability evidence, and saved forecast outputs."
)

WINNER_DIR = PROJECT_ROOT / "models" / "final_winner_package"
BUNDLE_DIR = WINNER_DIR / "streamlit_model_bundles"
BUNDLE_MANIFEST_PATH = BUNDLE_DIR / "manifest.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
LOCATIONS_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "locations_metadata.csv"

REFINEMENT_SUMMARY_PATH = WINNER_DIR / "final_hybrid_refinement_summary.json"
REFINEMENT_RESULTS_PATH = WINNER_DIR / "final_hybrid_refinement_results.csv"
CALIBRATION_SUMMARY_PATH = WINNER_DIR / "winner_calibration_summary.json"
MODEL_COMPARISON_PATH = WINNER_DIR / "final_model_comparison.csv"
SHAP_IMPORTANCE_PATH = WINNER_DIR / "final_model_shap_importance.csv"
RAW_CURVE_PATH = WINNER_DIR / "winner_uncalibrated_curve.csv"
CALIBRATED_CURVE_PATH = WINNER_DIR / "winner_climate_regime_isotonic_curve.csv"
THRESHOLD_PROFILES_PATH = WINNER_DIR / "baseline_threshold_profiles.csv"
FINAL_SUMMARY_PATH = WINNER_DIR / "final_model_summary.md"
RETAINED_BASELINE_SUMMARY_PATH = WINNER_DIR / "retained_logistic_baseline_summary.json"
ROBUSTNESS_SUMMARY_PATH = WINNER_DIR / "robustness_summary.json"
ROBUSTNESS_TIME_WINDOWS_PATH = WINNER_DIR / "robustness_time_windows.csv"
ROBUSTNESS_LOCATION_PATH = WINNER_DIR / "robustness_by_location.csv"
ROBUSTNESS_SEASON_PATH = WINNER_DIR / "robustness_by_season.csv"
ROBUSTNESS_CLIMATE_PATH = WINNER_DIR / "robustness_by_climate_regime.csv"
LSTM_SUMMARY_PATH = WINNER_DIR / "lstm_summary.json"
GRU_SUMMARY_PATH = WINNER_DIR / "gru_summary.json"
ATTENTION_SUMMARY_PATH = WINNER_DIR / "attention_summary.json"
DENSE_SUMMARY_PATH = WINNER_DIR / "dense_nn_summary.json"

SHAP_BAR_PATH = FIGURES_DIR / "fig_54_final_hybrid_shap_bar.png"
SHAP_BEESWARM_PATH = FIGURES_DIR / "fig_55_final_hybrid_shap_beeswarm.png"
SHAP_WATERFALL_PATH = FIGURES_DIR / "fig_56_final_hybrid_shap_waterfall.png"
ROBUSTNESS_TIME_WINDOWS_FIGURE_PATH = FIGURES_DIR / "fig_63_robustness_time_windows.png"
ROBUSTNESS_SEASON_FIGURE_PATH = FIGURES_DIR / "fig_64_robustness_by_season.png"
ROBUSTNESS_CLIMATE_FIGURE_PATH = FIGURES_DIR / "fig_65_robustness_by_climate_regime.png"
ROBUSTNESS_LOCATION_FIGURE_PATH = FIGURES_DIR / "fig_66_robustness_by_location.png"

MISSING_HEATMAP_PATH = FIGURES_DIR / "fig_01_missing_heatmap.png"
MISSING_BAR_PATH = FIGURES_DIR / "fig_02_missing_bar.png"
MNAR_BOXPLOTS_PATH = FIGURES_DIR / "fig_04_mnar_boxplots.png"
MISSINGNESS_CORR_PATH = FIGURES_DIR / "fig_05_missingness_correlation.png"
OBS_PER_LOCATION_PATH = FIGURES_DIR / "fig_06_observations_per_location.png"
OBS_PER_YEAR_PATH = FIGURES_DIR / "fig_07_observations_per_year.png"
CLASS_IMBALANCE_PATH = FIGURES_DIR / "fig_08_class_imbalance.png"
CORR_HEATMAP_PATH = FIGURES_DIR / "fig_16_correlation_heatmap.png"
RAIN_CORRELATIONS_PATH = FIGURES_DIR / "fig_17_rain_correlations.png"
OUTLIER_BOXPLOTS_PATH = FIGURES_DIR / "fig_21_outlier_boxplots.png"
SEASONAL_PATTERNS_PATH = FIGURES_DIR / "fig_22_seasonal_patterns.png"
HUMIDITY_RAINFALL_SCATTER_PATH = FIGURES_DIR / "fig_25_scatter_humidity_rainfall.png"
DIFF_FEATURES_BOXPLOTS_PATH = FIGURES_DIR / "fig_diff_features_boxplots.png"
MONTH_CIRCULAR_PATH = FIGURES_DIR / "fig_month_circular.png"

# Supplementary exploration and experiment figures (parallel investigations).
EXTRA_FIG_DIR = FIGURES_DIR / "fig_olesia"
HCA_CLUSTERS_PATH = EXTRA_FIG_DIR / "HCA_Clusters.png"
NCC_ZONE8_PROXY_PATH = EXTRA_FIG_DIR / "fig_ncczones_rainintensity.png"
PR_AUC_PER_EPOCH_PATH = FIGURES_DIR / "fig_44_dense_nn_learning_curve.png"
CIRCULAR_YEAR_PATH = EXTRA_FIG_DIR / "day_of_year_circular_encoding.png"
CIRCULAR_WIND_PATH = EXTRA_FIG_DIR / "wind_circular_encoding.png"
CHRONOLOGICAL_SPLIT_PATH = EXTRA_FIG_DIR / "Chronological_Split.png"
TIME_SERIES_SPLIT_PATH = EXTRA_FIG_DIR / "TimeSeriesSplit.png"
OBS_YEARS_PER_LOCATION = EXTRA_FIG_DIR / "observation_years_per_location.png"
CHRONOLOGICAL_SPLIT_PATH = EXTRA_FIG_DIR / "Chronological_Split.png"
TIMESERIES_SPLIT_PATH = EXTRA_FIG_DIR / "TimeSeriesSplit.png"
DAY_OF_YEAR_CIRCULAR_PATH = EXTRA_FIG_DIR / "day_of_year_circular_encoding.png"
WIND_CIRCULAR_PATH = EXTRA_FIG_DIR / "wind_circular_encoding.png"
MISSING_VALUES_PIE_PATH = EXTRA_FIG_DIR / "missing_values_pie.png"
ROWS_WITH_NANS_PERCENTAGE_PATH = EXTRA_FIG_DIR / "rows_with_nans_percentage.png"
DATA_LOSS_PER_LOCATION_PATH = EXTRA_FIG_DIR / "fig_data_loss_per_location_7+NaNs.png"
MISSING_SENSORS_HEATMAP_PATH = EXTRA_FIG_DIR / "fig_missing_by_location_sensors.png"
KDE_ELEVATION_PATH = EXTRA_FIG_DIR / "fig_kde_elevation_raintomorrow.png"
ELEVATION_BY_NCC_PATH = EXTRA_FIG_DIR / "fig_ncczones_elevation_raintomorrow.png"
RAINFALLZONES_INTENSITY_PATH = EXTRA_FIG_DIR / "fig_rainfallzones_rainintensity.png"
KOPPEN_HUMIDITY_PATH = EXTRA_FIG_DIR / "koppenzones_humidity.png"
KOPPEN_RAIN_FISCAL_PATH = EXTRA_FIG_DIR / "rain_trend_koppen_zone_fiscal.png"
NCC_RAIN_FISCAL_PATH = EXTRA_FIG_DIR / "rain_trend_ncc_zone_fiscal.png"
KOPPEN_RAINTOMORROW_HEATMAP_PATH = EXTRA_FIG_DIR / "fig_koppenzones_raintomorrow_heatmap.png"
HEATMAP_VAR_CORR_PATH = EXTRA_FIG_DIR / "heatmap_variable_correlations.png"
HUMIDITY_PRESSURE_SCATTER_PATH = EXTRA_FIG_DIR / "humidity_pressure_raintomorrow.png"
HUMIDITY3PM_RAIN_PATH = EXTRA_FIG_DIR / "humidity3pm_raintomorrow.png"
CLOUD3PM_RAIN_PATH = EXTRA_FIG_DIR / "cloud3pm_raintomorrow.png"
CLOUD_COVERAGE_COUNTS_PATH = EXTRA_FIG_DIR / "cloud_coverage_counts.png"
RAINFALL_DIST_RAIN_TODAY_PATH = EXTRA_FIG_DIR / "rainfall_dist_rain_today.png"
DAYDIFF_CORR_RAIN_PATH = EXTRA_FIG_DIR / "fig_corr_daydiff_raintomorrow.png"
ATMOSPHERIC_MOMENTUM_DAY_PATH = EXTRA_FIG_DIR / "fig_atmospheric_momentum_daydiff.png"
ATMOSPHERIC_MOMENTUM_OVERNIGHT_PATH = EXTRA_FIG_DIR / "fig_atmospheric_momentum_overnightdiff.png"
KOPPEN_CORR_FEAT_TARGET_PATH = EXTRA_FIG_DIR / "fig_corr_koppenzones_features_raintomorrow.png"
FEATURE_IMPORTANCES_XGB_PATH = EXTRA_FIG_DIR / "feature_importances_calibrated.png"
MUTUAL_INFORMATION_PATH = EXTRA_FIG_DIR / "mutual_information.png"
CORR_TEMP_MAXTEMP_PATH = EXTRA_FIG_DIR / "corr_temp3pm_maxtemp.png"
DENDROGRAM_PATH = EXTRA_FIG_DIR / "Dendrogram - Hierarchical Clustering.png"
HCA_CLUSTERS_PATH = EXTRA_FIG_DIR / "HCA_Clusters.png"
KMEANS_ELBOW_PATH = EXTRA_FIG_DIR / "KMeans Elbow Method Optimal Number of Location Clusters.png"
DNN_LOSS_CURVE_PATH = EXTRA_FIG_DIR / "DNN Sequential Loss Curve.png"
THRESHOLD_PR_F1_PATH = EXTRA_FIG_DIR / "Precision Recall F1 vs Threshold.png"
LEARNING_CURVE_FINAL_PATH = EXTRA_FIG_DIR / "learning_curve_final.png"
CALIBRATION_BEFORE_PATH = EXTRA_FIG_DIR / "calibration_curve.png"
CALIBRATION_AFTER_PATH = EXTRA_FIG_DIR / "calibration_curve_calibrated.png"
SHAP_FINAL_MODEL_PATH = EXTRA_FIG_DIR / "shap_final_model.png"
FEATURE_IMPORTANCES_CALIBRATED_PATH = EXTRA_FIG_DIR / "feature_importances_calibrated.png"
BEST_MODEL_COMPARISON_FIGURE_PATH = FIGURES_DIR / "fig_67_best_model_comparison.png"
FINAL_WINNER_THRESHOLD_FIGURE_PATH = FIGURES_DIR / "fig_68_final_winner_threshold_curve.png"
CALIBRATION_METHOD_COMPARISON_PATH = FIGURES_DIR / "fig_69_calibration_method_comparison.png"
RELIABILITY_CURVES_PATH = FIGURES_DIR / "fig_70_reliability_curves.png"

# Integrated cross-family evidence figures
INTEGRATED_DIR = FIGURES_DIR / "integrated_evidence"
INTEGRATED_XGB_LEARNING_PATH = INTEGRATED_DIR / "integrated_xgboost_learning_curve.png"
INTEGRATED_XGB_SHAP_PATH = INTEGRATED_DIR / "integrated_xgboost_shap_summary.png"
INTEGRATED_XGB_CALIB_BEFORE_PATH = INTEGRATED_DIR / "integrated_xgboost_calibration_before.png"
INTEGRATED_XGB_CALIB_AFTER_PATH = INTEGRATED_DIR / "integrated_xgboost_calibration_after.png"
INTEGRATED_XGB_FEATURE_IMP_PATH = INTEGRATED_DIR / "integrated_calibrated_xgboost_feature_importance.png"
INTEGRATED_KOPPEN_HEATMAP_PATH = INTEGRATED_DIR / "integrated_koppenzones_raintomorrow_heatmap.png"
INTEGRATED_RAINFALL_ZONES_PATH = INTEGRATED_DIR / "integrated_rainfallzones_raintomorrow.png"

CACHE_TTL_DATA = "6h"
CACHE_TTL_PREDICTIONS = "1h"

MODEL_STUDIO_ORDER = [
    "final_hybrid_baseline_raw",
    "baseline_retuned_climate_isotonic",
    "lstm_context_14_regularized",
    "gru_context_21_deep",
]

PRESENTATION_NOTES = {
    "final_hybrid_baseline_raw": "This is the final project winner because it offered the strongest overall balance on the chosen holdout evaluation.",
    "cnn_14_dilated": "This was the strongest deep-learning alternative, but it still remained slightly below the final winner on the main decision metric.",
    "geo_context_challenger": "This challenger added useful contextual information, but the gain was not enough to replace the final winner.",
    "hybrid_calibrated_climate_isotonic": "This is the preferred calibrated probability view. It improves reliability, but it is not the top classification winner.",
    "cnn_14_light": "This lighter CNN served as a useful benchmark, but it remained below the final winner on the holdout comparison.",
}

SELECTION_BASIS_COPY = {
    "validation_first_chronological_split": "It was assessed with a validation-first chronological split so the selection remained faithful to time order.",
    "validation_first_plus_time_aware_calibration_check": "It was assessed with a validation-first comparison and an additional time-aware calibration check.",
    "time_series_oof_climate_regime_isotonic": "It was built with a time-series out-of-fold calibration strategy by climate regime.",
}


st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")

def inject_theme() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"]  {
            font-family: "Aptos", "Segoe UI", "Trebuchet MS", sans-serif;
            color: #21323a;
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(38,111,112,0.10), transparent 26%),
                radial-gradient(circle at top right, rgba(184,106,59,0.10), transparent 22%),
                linear-gradient(180deg, #f7f4ee 0%, #f1f4f1 100%);
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(24,52,60,0.98) 0%, rgba(34,79,84,0.96) 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        section[data-testid="stSidebar"] * {
            color: #f8faf7;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            font-size: 1.05rem !important;
            line-height: 1.2 !important;
        }
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            font-size: 0.84rem !important;
            line-height: 1.35 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] {
            font-size: 0.72rem !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
            font-size: 0.95rem !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] label {
            padding-top: 0.15rem;
            padding-bottom: 0.15rem;
        }
        section[data-testid="stSidebar"] div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: none;
        }
        h1, h2, h3, h4 {
            color: #173848;
            letter-spacing: -0.01em;
        }
        p, li, label, div[data-testid="stMarkdownContainer"] {
            color: #324852;
            line-height: 1.55;
        }
        .hero-card {
            background: linear-gradient(135deg, #173848 0%, #245866 55%, #b86a3b 100%);
            color: white; padding: 1.6rem 1.75rem; border-radius: 26px;
            box-shadow: 0 26px 60px rgba(23,56,72,0.18); margin-bottom: 1.2rem;
            position: relative; overflow: hidden;
        }
        .hero-card:before {
            content: "";
            position: absolute;
            width: 320px;
            height: 320px;
            right: -110px;
            top: -150px;
            background: radial-gradient(circle, rgba(255,255,255,0.18), transparent 62%);
        }
        .hero-card h1 {
            margin: 0;
            font-size: 2.2rem;
            line-height: 1.08;
            font-family: Georgia, "Times New Roman", serif;
            position: relative;
        }
        .hero-card p { margin: 0.6rem 0 0 0; font-size: 1rem; color: rgba(255,255,255,0.94); max-width: 56rem; }
        .section-card {
            background: rgba(255,255,255,0.90); border: 1px solid rgba(23,56,72,0.10);
            padding: 1rem 1.1rem; border-radius: 18px; box-shadow: 0 10px 28px rgba(23,56,72,0.06);
        }
        .eyebrow { text-transform: uppercase; letter-spacing: 0.08em; font-size: 0.78rem; font-weight: 700; color: #2d6a73; margin-bottom: 0.35rem; }
        .note { color: #405860; font-size: 0.98rem; }
        .hero-tags {
            display: flex;
            gap: 0.45rem;
            flex-wrap: wrap;
            margin-top: 0.9rem;
            position: relative;
        }
        .hero-tag {
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.22);
            border-radius: 999px;
            padding: 0.28rem 0.7rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: rgba(255,255,255,0.95);
        }
        .highlight-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.85rem;
            margin: 1rem 0 1.1rem 0;
        }
        .highlight-card {
            background: rgba(255,255,255,0.92);
            border: 1px solid rgba(23,56,72,0.08);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            box-shadow: 0 10px 26px rgba(23,56,72,0.06);
        }
        .highlight-kicker {
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            font-weight: 700;
            color: #2d6a73;
            margin-bottom: 0.25rem;
        }
        .highlight-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #173848;
            margin-bottom: 0.2rem;
            line-height: 1.15;
        }
        .highlight-copy {
            font-size: 0.9rem;
            color: #516872;
        }
        .annotation-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 0.9rem;
            margin: 1rem 0 1.2rem 0;
        }
        .annotation-card {
            background: rgba(255,255,255,0.94);
            border: 1px solid rgba(23,56,72,0.08);
            border-top: 4px solid #b86a3b;
            border-radius: 18px;
            padding: 1rem 1rem 0.95rem 1rem;
            box-shadow: 0 10px 24px rgba(23,56,72,0.05);
        }
        .annotation-title {
            font-size: 1rem;
            font-weight: 700;
            color: #173848;
            margin-bottom: 0.35rem;
        }
        .annotation-body {
            font-size: 0.94rem;
            color: #405860;
            line-height: 1.55;
        }
        .story-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin: 0.85rem 0 0.4rem 0;
        }
        .story-pill {
            background: rgba(45,106,115,0.08);
            color: #245866;
            border: 1px solid rgba(45,106,115,0.10);
            border-radius: 999px;
            padding: 0.26rem 0.72rem;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
        }
        .stTabs [data-baseweb="tab"] {
            background: rgba(255,255,255,0.76);
            border-radius: 999px;
            border: 1px solid rgba(23,56,72,0.10);
            padding: 0.48rem 0.95rem;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #173848 0%, #245866 100%);
            color: white;
        }
        .stTabs [aria-selected="true"] p, .stTabs [aria-selected="true"] span {
            color: white !important;
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,0.90); border: 1px solid rgba(23,56,72,0.08);
            padding: 0.7rem 0.9rem; border-radius: 16px; box-shadow: 0 8px 24px rgba(23,56,72,0.05);
        }
        div[data-baseweb="select"] > div,
        div[data-testid="stDateInput"] > div,
        div[data-testid="stNumberInput"] > div {
            background: rgba(255,255,255,0.92);
            border-color: rgba(23,56,72,0.15);
        }
        div[data-testid="stExpander"] {
            background: rgba(255,255,255,0.84);
            border: 1px solid rgba(23,56,72,0.08);
            border-radius: 16px;
        }
        div[data-testid="stAlert"] {
            background: rgba(255,255,255,0.90);
            border: 1px solid rgba(23,56,72,0.10);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def percent(value: float) -> str:
    return f"{100 * float(value):.2f}%"


def humanize_selection_basis(value: str) -> str:
    if not value:
        return "Selection rule not available."
    return SELECTION_BASIS_COPY.get(value, value.replace("_", " ").capitalize() + ".")


def format_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    table = df[
        [
            "rank",
            "display_label",
            "selection_threshold",
            "test_roc_auc",
            "test_f1",
            "test_precision",
            "test_recall",
            "recommendation",
        ]
    ].copy()
    return table.rename(
        columns={
            "rank": "Rank",
            "display_label": "Model view",
            "selection_threshold": "Threshold",
            "test_roc_auc": "ROC-AUC",
            "test_f1": "F1",
            "test_precision": "Rain precision",
            "test_recall": "Rain recall",
            "recommendation": "Interpretation",
        }
    )


def build_model_studio_table(bundles: list[dict]) -> pd.DataFrame:
    rows = []
    for bundle in bundles:
        metrics = bundle["metrics"]
        rows.append(
            {
                "model_key": bundle["model_key"],
                "label": bundle["label"],
                "category": bundle["category"],
                "selection_role": bundle["selection_role"],
                "algorithm": bundle["algorithm"],
                "threshold": bundle["threshold"],
                "feature_set_name": bundle["feature_set_name"],
                "feature_count": bundle["feature_count"],
                "forecast_capability": bool(bundle.get("forecast_capability")),
                "test_roc_auc": float(metrics["test_roc_auc"]),
                "test_pr_auc": float(metrics.get("test_pr_auc", float("nan"))),
                "test_f1": float(metrics["test_f1"]),
                "test_precision": float(metrics["test_precision"]),
                "test_recall": float(metrics["test_recall"]),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["category_order"] = table["category"].map({"Machine learning": 0, "Deep learning": 1}).fillna(9)
        table = table.sort_values(["category_order", "test_f1"], ascending=[True, False]).reset_index(drop=True)
        table["rank"] = table["test_f1"].rank(method="dense", ascending=False).astype(int)
        table = table.drop(columns=["category_order"])
    return table


def format_threshold_profiles_table(df: pd.DataFrame) -> pd.DataFrame:
    table = df[
        [
            "selection_metric",
            "threshold",
            "validation_f1",
            "validation_precision",
            "validation_recall",
            "test_f1",
            "test_precision",
            "test_recall",
        ]
    ].copy()
    return table.rename(
        columns={
            "selection_metric": "Optimization target",
            "threshold": "Threshold",
            "validation_f1": "Validation F1",
            "validation_precision": "Validation precision",
            "validation_recall": "Validation recall",
            "test_f1": "Test F1",
            "test_precision": "Test precision",
            "test_recall": "Test recall",
        }
    )


def format_shap_table(df: pd.DataFrame) -> pd.DataFrame:
    table = df[["feature", "mean_abs_shap"]].copy()
    return table.rename(columns={"feature": "Feature", "mean_abs_shap": "Mean absolute SHAP"})


def format_model_studio_table(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    for column in [
        "rank",
        "label",
        "category",
        "selection_role",
        "feature_set_name",
        "feature_count",
        "test_roc_auc",
        "test_f1",
        "test_precision",
        "test_recall",
    ]:
        if column not in working.columns:
            working[column] = float("nan")
    table = working[
        [
            "rank",
            "label",
            "category",
            "selection_role",
            "feature_set_name",
            "feature_count",
            "test_roc_auc",
            "test_f1",
            "test_precision",
            "test_recall",
        ]
    ].copy()
    return table.rename(
        columns={
            "rank": "Rank",
            "label": "Model",
            "category": "Family",
            "selection_role": "Role",
            "feature_set_name": "Feature surface",
            "feature_count": "Features",
            "test_roc_auc": "ROC-AUC",
            "test_f1": "F1",
            "test_precision": "Precision",
            "test_recall": "Recall",
        }
    )


def render_annotation_grid(items: list[tuple[str, str]]) -> None:
    if not items:
        return
    per_row = min(2, len(items))
    for start in range(0, len(items), per_row):
        row = items[start : start + per_row]
        cols = st.columns(len(row))
        for col, (title, body) in zip(cols, row):
            with col:
                st.markdown(f"**{title}**")
                st.write(body)


def build_model_ranking_chart(comparison_df: pd.DataFrame):
    chart_df = comparison_df.copy()
    if "test_pr_auc" not in chart_df.columns:
        chart_df["test_pr_auc"] = float("nan")
    chart_df["group"] = chart_df["rank"].eq(1).map({True: "Final winner", False: "Shortlisted alternative"})
    sort_order = chart_df.sort_values("test_f1", ascending=True)["display_label"].tolist()
    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            y=alt.Y("display_label:N", sort=sort_order, title=None),
            x=alt.X("test_f1:Q", title="Holdout F1"),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(
                    domain=["Final winner", "Shortlisted alternative"],
                    range=["#245866", "#b9c9c1"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("display_label:N", title="Model view"),
                alt.Tooltip("test_f1:Q", title="Holdout F1", format=".4f"),
                alt.Tooltip("test_roc_auc:Q", title="ROC-AUC", format=".4f"),
                alt.Tooltip("test_pr_auc:Q", title="PR-AUC", format=".4f"),
                alt.Tooltip("test_precision:Q", title="Rain precision", format=".4f"),
                alt.Tooltip("test_recall:Q", title="Rain recall", format=".4f"),
            ],
        )
        .properties(height=280)
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", baseline="middle", dx=6, color="#173848")
        .encode(
            y=alt.Y("display_label:N", sort=sort_order, title=None),
            x=alt.X("test_f1:Q"),
            text=alt.Text("test_f1:Q", format=".4f"),
        )
    )
    return bars + labels


def build_model_studio_chart(model_df: pd.DataFrame):
    chart_df = model_df.copy()
    if "test_pr_auc" not in chart_df.columns:
        chart_df["test_pr_auc"] = float("nan")
    sort_order = chart_df.sort_values("test_f1", ascending=True)["label"].tolist()
    bars = (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            y=alt.Y("label:N", sort=sort_order, title=None),
            x=alt.X("test_f1:Q", title="Holdout F1"),
            color=alt.Color(
                "category:N",
                scale=alt.Scale(
                    domain=["Machine learning", "Deep learning"],
                    range=["#245866", "#b86a3b"],
                ),
                title="Model family",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Model"),
                alt.Tooltip("category:N", title="Family"),
                alt.Tooltip("selection_role:N", title="Role"),
                alt.Tooltip("test_roc_auc:Q", title="ROC-AUC", format=".4f"),
                alt.Tooltip("test_pr_auc:Q", title="PR-AUC", format=".4f"),
                alt.Tooltip("test_f1:Q", title="F1", format=".4f"),
                alt.Tooltip("test_precision:Q", title="Precision", format=".4f"),
                alt.Tooltip("test_recall:Q", title="Recall", format=".4f"),
            ],
        )
        .properties(height=260)
    )
    labels = (
        alt.Chart(chart_df)
        .mark_text(align="left", baseline="middle", dx=6, color="#173848")
        .encode(
            y=alt.Y("label:N", sort=sort_order, title=None),
            x=alt.X("test_f1:Q"),
            text=alt.Text("test_f1:Q", format=".4f"),
        )
    )
    return bars + labels


def build_focus_location_chart(summary_df: pd.DataFrame, chosen_location: str):
    chart_df = summary_df[["location", "mean_p_rain"]].copy()
    top_df = chart_df.nlargest(8, "mean_p_rain")
    if chosen_location not in top_df["location"].tolist():
        focus_row = chart_df.loc[chart_df["location"] == chosen_location]
        if not focus_row.empty:
            top_df = pd.concat([top_df, focus_row], ignore_index=True).drop_duplicates(subset=["location"], keep="first")
    top_df["group"] = top_df["location"].eq(chosen_location).map({True: "Selected location", False: "Other retained locations"})
    sort_order = top_df.sort_values("mean_p_rain", ascending=True)["location"].tolist()
    return (
        alt.Chart(top_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            y=alt.Y("location:N", sort=sort_order, title=None),
            x=alt.X("mean_p_rain:Q", title="Average rain probability"),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=["Selected location", "Other retained locations"], range=["#b86a3b", "#6f9c96"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("location:N", title="Location"),
                alt.Tooltip("mean_p_rain:Q", title="Average rain probability", format=".3f"),
            ],
        )
        .properties(height=280)
    )


def build_day_probability_chart(day_df: pd.DataFrame, chosen_location: str):
    chart_df = day_df[["location", "p_rain"]].copy()
    top_df = chart_df.nlargest(8, "p_rain")
    if chosen_location not in top_df["location"].tolist():
        focus_row = chart_df.loc[chart_df["location"] == chosen_location]
        if not focus_row.empty:
            top_df = pd.concat([top_df, focus_row], ignore_index=True).drop_duplicates(subset=["location"], keep="first")
    top_df["group"] = top_df["location"].eq(chosen_location).map({True: "Selected location", False: "Other retained locations"})
    sort_order = top_df.sort_values("p_rain", ascending=True)["location"].tolist()
    return (
        alt.Chart(top_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            y=alt.Y("location:N", sort=sort_order, title=None),
            x=alt.X("p_rain:Q", title="Rain probability"),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=["Selected location", "Other retained locations"], range=["#b86a3b", "#6f9c96"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("location:N", title="Location"),
                alt.Tooltip("p_rain:Q", title="Rain probability", format=".3f"),
            ],
        )
        .properties(height=280)
    )


def preferred_location(locations: list[str]) -> str:
    for candidate in ["Sydney", "Melbourne", "Brisbane", "Perth", "Canberra"]:
        if candidate in locations:
            return candidate
    return locations[0] if locations else ""


def render_hero(title: str, subtitle: str) -> None:
    st.markdown("##### Weather Prediction Project")
    st.title(title)
    st.markdown(subtitle)
    render_story_pills(["Retained final models", "Cross-family ranking", "Saved forecast evidence"])


def render_section_header(title: str, description: str) -> None:
    st.markdown(f"### {title}")
    st.markdown(description)


def render_highlight_cards(cards: list[tuple[str, str, str]]) -> None:
    if not cards:
        return
    per_row = min(4, len(cards))
    for start in range(0, len(cards), per_row):
        row = cards[start : start + per_row]
        cols = st.columns(len(row))
        for col, (kicker, value, copy) in zip(cols, row):
            with col:
                st.markdown(f"**{kicker}**")
                st.markdown(f"### {value}")
                st.caption(copy)


def render_story_pills(items: list[str]) -> None:
    if items:
        st.caption(" • ".join(items))


def render_figure_story(title: str, path: Path, interpretation: str, caption: str | None = None) -> None:
    st.markdown(f"#### {title}")
    if path.exists():
        st.image(str(path), caption=caption or title, use_container_width=True)
        st.markdown(interpretation)
    else:
        st.warning(f"Missing figure: {path.name}")


def render_figure_story_row(items: list[tuple[str, Path, str, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (title, path, interpretation, caption) in zip(cols, items):
        with col:
            render_figure_story(title, path, interpretation, caption)


def render_simple_figure(title: str, path: Path, caption: str | None = None) -> None:
    st.markdown(f"#### {title}")
    if path.exists():
        st.image(str(path), caption=caption or title, use_container_width=True)
    else:
        st.warning(f"Missing figure: {path.name}")


def render_simple_figure_row(items: list[tuple[str, Path, str | None]]) -> None:
    cols = st.columns(len(items))
    for col, (title, path, caption) in zip(cols, items):
        with col:
            render_simple_figure(title, path, caption)


def resolve_packaged_figure_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.exists():
        return path
    packaged_path = FIGURES_DIR / path.name
    if packaged_path.exists():
        return packaged_path
    return path


def render_bundle_figure_gallery(figures: list[dict]) -> None:
    if not figures:
        st.info("This saved bundle does not include extra figure exports.")
        return
    per_row = min(3, len(figures))
    for start in range(0, len(figures), per_row):
        row = figures[start : start + per_row]
        cols = st.columns(len(row))
        for col, figure in zip(cols, row):
            with col:
                st.markdown(f"**{figure['title']}**")
                path = resolve_packaged_figure_path(figure["path"])
                if path.exists():
                    st.image(str(path), caption=figure["title"], use_container_width=True)
                else:
                    st.warning(f"Missing figure: {path.name}")
                st.caption(figure["note"])


@st.cache_data(ttl=CACHE_TTL_DATA, max_entries=8, show_spinner=False)
def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(ttl=CACHE_TTL_DATA, max_entries=8, show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(ttl=CACHE_TTL_DATA, max_entries=1, show_spinner=False)
def load_locations_metadata() -> pd.DataFrame:
    metadata = load_csv(str(LOCATIONS_METADATA_PATH))
    keep_cols = [col for col in ["location", "lat", "lon", "elevation"] if col in metadata.columns]
    return metadata[keep_cols].drop_duplicates(subset=["location"])


def attach_location_coordinates(prediction_frame: pd.DataFrame) -> pd.DataFrame:
    if "location" not in prediction_frame.columns:
        return prediction_frame
    metadata = load_locations_metadata()
    working = prediction_frame.copy()
    if "lat" in working.columns and "lon" in working.columns:
        merged = working.merge(metadata, on="location", how="left", suffixes=("", "_meta"))
        merged["lat"] = merged["lat"].fillna(merged.get("lat_meta"))
        merged["lon"] = merged["lon"].fillna(merged.get("lon_meta"))
        if "elevation" not in merged.columns and "elevation" in metadata.columns:
            merged["elevation"] = merged.get("elevation_meta")
        for col in ["lat_meta", "lon_meta", "elevation_meta"]:
            if col in merged.columns:
                merged = merged.drop(columns=[col])
        return merged
    return working.merge(metadata, on="location", how="left")


@st.cache_data(ttl=CACHE_TTL_PREDICTIONS, max_entries=8, show_spinner=False)
def load_pickle(path: str):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


@st.cache_data(ttl=CACHE_TTL_PREDICTIONS, max_entries=1, show_spinner=False)
def load_model_manifest() -> dict:
    return load_json(str(BUNDLE_MANIFEST_PATH))


def normalize_model_bundle(bundle: dict) -> dict:
    model_key = str(bundle.get("model_key", ""))
    if model_key == "baseline_retuned_climate_isotonic":
        bundle["label"] = "CatBoost - Retuned Climate-Isotonic Benchmark"
        bundle["selection_role"] = "Saved ML calibration-side benchmark"
        bundle["description"] = (
            "A locked CatBoost plus climate-regime isotonic benchmark kept in Streamlit as an importable "
            "machine-learning comparison bundle. It supports the calibration and refinement discussion without "
            "claiming to be the sole official non-winning ML shortlist entry."
        )
        bundle["storyline"] = [
            "This saved CatBoost calibration-side bundle stays close to the final winner and supports the reliability discussion.",
            "The late notebooks separate this from the narrower locked refinement shortlist instead of treating it as the one definitive non-winning ML alternative.",
            "Streamlit loads it as a fixed `.pkl` benchmark rather than rerunning any calibration workflow live.",
        ]
    elif model_key in {"lstm_context_14_regularized", "gru_context_21_deep"}:
        bundle["selection_role"] = "Saved deep benchmark"
    return bundle


def resolve_project_path(path_value: str) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_bundle_prediction_frame(bundle: dict) -> pd.DataFrame | None:
    prediction_frame = bundle.get("prediction_frame")
    if isinstance(prediction_frame, pd.DataFrame) and not prediction_frame.empty:
        return prediction_frame

    prediction_csv = bundle.get("prediction_csv")
    if prediction_csv:
        csv_path = resolve_project_path(str(prediction_csv))
        if csv_path.exists():
            return load_csv(str(csv_path))

    return None


@st.cache_data(ttl=CACHE_TTL_PREDICTIONS, max_entries=8, show_spinner=False)
def load_model_bundle(model_key: str) -> dict:
    bundle = normalize_model_bundle(load_pickle(str(BUNDLE_DIR / f"{model_key}.pkl")))
    prediction_frame = load_bundle_prediction_frame(bundle)
    if isinstance(prediction_frame, pd.DataFrame) and not prediction_frame.empty:
        working = attach_location_coordinates(prediction_frame)
        if "date" in working.columns:
            working["date"] = pd.to_datetime(working["date"])
            working["date_label"] = working["date"].dt.strftime("%Y-%m-%d")
        if "forecast_date" in working.columns:
            working["forecast_date"] = pd.to_datetime(working["forecast_date"])
            working["forecast_date_label"] = working["forecast_date"].dt.strftime("%Y-%m-%d")
        bundle["prediction_frame"] = working
    return bundle


@st.cache_data(ttl=CACHE_TTL_PREDICTIONS, max_entries=1, show_spinner=False)
def load_model_catalog() -> list[dict]:
    manifest = load_model_manifest()
    return [load_model_bundle(model_key) for model_key in manifest["model_order"]]


@st.cache_data(ttl=CACHE_TTL_DATA, max_entries=1, show_spinner=False)
def build_official_story_model_df() -> pd.DataFrame:
    refinement_summary = load_json(str(REFINEMENT_SUMMARY_PATH))
    retained_baseline = load_json(str(RETAINED_BASELINE_SUMMARY_PATH))
    comparison_df = load_csv(str(MODEL_COMPARISON_PATH))
    lstm_summary = load_json(str(LSTM_SUMMARY_PATH))
    gru_summary = load_json(str(GRU_SUMMARY_PATH))
    attention_summary = load_json(str(ATTENTION_SUMMARY_PATH))
    dense_summary = load_json(str(DENSE_SUMMARY_PATH))

    baseline = refinement_summary["baseline_result"]
    logistic = retained_baseline["holdout_metrics"]

    def comparison_row(model_view: str) -> pd.Series:
        return comparison_df.loc[comparison_df["model_view"] == model_view].iloc[0]

    cnn_row = comparison_row("cnn_14_dilated")
    calibrated_row = comparison_row("hybrid_calibrated_climate_isotonic")

    rows = [
        {
            "label": "CatBoost - Final Hybrid Winner",
            "category": "Machine learning",
            "selection_role": "Final classifier",
            "feature_set_name": "68-feature hybrid-plus-core winner representation",
            "feature_count": int(baseline["feature_count"]),
            "threshold": float(baseline["selection_threshold"]),
            "test_roc_auc": float(baseline["test_roc_auc"]),
            "test_f1": float(baseline["test_f1"]),
            "test_precision": float(baseline["test_precision"]),
            "test_recall": float(baseline["test_recall"]),
        },
        {
            "label": "Logistic Regression - Retained Baseline",
            "category": "Machine learning",
            "selection_role": "Interpretable benchmark",
            "feature_set_name": "aligned top-25 feature table",
            "feature_count": 25,
            "threshold": float(retained_baseline["selection_threshold"]),
            "test_roc_auc": float(logistic["roc_auc"]),
            "test_f1": float(logistic["f1"]),
            "test_precision": float(logistic["precision"]),
            "test_recall": float(logistic["recall"]),
        },
        {
            "label": "Climate-Regime Isotonic View",
            "category": "Machine learning",
            "selection_role": "Best probability-reliability view",
            "feature_set_name": "68-feature hybrid-plus-core winner representation",
            "feature_count": 68,
            "threshold": float(calibrated_row["selection_threshold"]),
            "test_roc_auc": float(calibrated_row["test_roc_auc"]),
            "test_f1": float(calibrated_row["test_f1"]),
            "test_precision": float(calibrated_row["test_precision"]),
            "test_recall": float(calibrated_row["test_recall"]),
        },
        {
            "label": "Temporal LSTM - 14-day Regularized",
            "category": "Deep learning",
            "selection_role": "Broader cross-family temporal leader",
            "feature_set_name": "rolling 68-driver sequence views",
            "feature_count": int(lstm_summary["feature_count"]),
            "threshold": float(lstm_summary["best_result"]["validation_threshold"]),
            "test_roc_auc": float(lstm_summary["best_result"]["test_roc_auc"]),
            "test_f1": float(lstm_summary["best_result"]["test_f1"]),
            "test_precision": float(lstm_summary["best_result"]["test_precision"]),
            "test_recall": float(lstm_summary["best_result"]["test_recall"]),
        },
        {
            "label": "Temporal GRU - 21-day Deeper Stack",
            "category": "Deep learning",
            "selection_role": "Broader cross-family recurrent challenger",
            "feature_set_name": "rolling 68-driver sequence views",
            "feature_count": int(gru_summary["feature_count"]),
            "threshold": float(gru_summary["best_result"]["validation_threshold"]),
            "test_roc_auc": float(gru_summary["best_result"]["test_roc_auc"]),
            "test_f1": float(gru_summary["best_result"]["test_f1"]),
            "test_precision": float(gru_summary["best_result"]["test_precision"]),
            "test_recall": float(gru_summary["best_result"]["test_recall"]),
        },
        {
            "label": "Temporal Attention - 14-day Wide",
            "category": "Deep learning",
            "selection_role": "Broader cross-family attention benchmark",
            "feature_set_name": "rolling 68-driver sequence views",
            "feature_count": int(attention_summary["feature_count"]),
            "threshold": float(attention_summary["best_result"]["validation_threshold"]),
            "test_roc_auc": float(attention_summary["best_result"]["test_roc_auc"]),
            "test_f1": float(attention_summary["best_result"]["test_f1"]),
            "test_precision": float(attention_summary["best_result"]["test_precision"]),
            "test_recall": float(attention_summary["best_result"]["test_recall"]),
        },
        {
            "label": "Temporal CNN - 14-day Dilated",
            "category": "Deep learning",
            "selection_role": "Locked refinement deep shortlist entry",
            "feature_set_name": "rolling 68-driver sequence views",
            "feature_count": 68,
            "threshold": float(cnn_row["selection_threshold"]),
            "test_roc_auc": float(cnn_row["test_roc_auc"]),
            "test_f1": float(cnn_row["test_f1"]),
            "test_precision": float(cnn_row["test_precision"]),
            "test_recall": float(cnn_row["test_recall"]),
        },
        {
            "label": "Dense Neural Net - 192-128-64 Tanh",
            "category": "Deep learning",
            "selection_role": "Strongest static deep benchmark",
            "feature_set_name": "68-feature scaled high-dimensional hybrid representation",
            "feature_count": int(dense_summary["feature_count"]),
            "threshold": float(dense_summary["best_result"]["validation_threshold"]),
            "test_roc_auc": float(dense_summary["best_result"]["test_roc_auc"]),
            "test_f1": float(dense_summary["best_result"]["test_f1"]),
            "test_precision": float(dense_summary["best_result"]["test_precision"]),
            "test_recall": float(dense_summary["best_result"]["test_recall"]),
        },
    ]
    table = pd.DataFrame(rows)
    table = table.sort_values(["test_f1", "test_roc_auc"], ascending=[False, False]).reset_index(drop=True)
    table["rank"] = range(1, len(table) + 1)
    return table


def calibration_chart(curve_df: pd.DataFrame, view_label: str) -> pd.DataFrame:
    result = curve_df[["mean_predicted_probability", "observed_frequency"]].copy()
    result["view"] = view_label
    return result


def build_robustness_time_chart(rolling_df: pd.DataFrame):
    chart_df = rolling_df[["split_name", "test_f1", "test_roc_auc"]].melt(
        id_vars="split_name",
        value_vars=["test_f1", "test_roc_auc"],
        var_name="metric",
        value_name="score",
    )
    chart_df["metric"] = chart_df["metric"].map(
        {"test_f1": "Holdout F1", "test_roc_auc": "Holdout ROC-AUC"}
    )
    return (
        alt.Chart(chart_df)
        .mark_line(point=True, strokeWidth=2.4)
        .encode(
            x=alt.X("split_name:N", title="Chronological window"),
            y=alt.Y("score:Q", title="Score"),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(domain=["Holdout F1", "Holdout ROC-AUC"], range=["#245866", "#b86a3b"]),
                title=None,
            ),
            tooltip=[
                alt.Tooltip("split_name:N", title="Window"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("score:Q", title="Score", format=".4f"),
            ],
        )
        .properties(height=300)
    )


def build_segment_bar_chart(segment_df: pd.DataFrame, title: str):
    chart_df = segment_df.loc[segment_df["eligible_for_summary"]].copy()
    chart_df = chart_df.sort_values("f1", ascending=True)
    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            y=alt.Y("segment_value:N", sort=chart_df["segment_value"].tolist(), title=None),
            x=alt.X("f1:Q", title=title),
            color=alt.Color(
                "f1:Q",
                scale=alt.Scale(scheme="tealblues"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("segment_value:N", title="Segment"),
                alt.Tooltip("support:Q", title="Support"),
                alt.Tooltip("roc_auc:Q", title="ROC-AUC", format=".4f"),
                alt.Tooltip("f1:Q", title="F1", format=".4f"),
                alt.Tooltip("precision:Q", title="Precision", format=".4f"),
                alt.Tooltip("recall:Q", title="Recall", format=".4f"),
            ],
        )
        .properties(height=max(220, 42 * len(chart_df)))
    )


def build_location_robustness_chart(location_df: pd.DataFrame):
    chart_df = location_df.loc[location_df["eligible_for_summary"]].copy()
    return (
        alt.Chart(chart_df)
        .mark_circle(size=90, opacity=0.75, stroke="white", strokeWidth=0.6)
        .encode(
            x=alt.X("support:Q", title="Location support"),
            y=alt.Y("f1:Q", title="Location-level F1"),
            color=alt.Color("climate_regime:N", title="Climate regime"),
            tooltip=[
                alt.Tooltip("segment_value:N", title="Location"),
                alt.Tooltip("climate_regime:N", title="Climate regime"),
                alt.Tooltip("support:Q", title="Support"),
                alt.Tooltip("roc_auc:Q", title="ROC-AUC", format=".4f"),
                alt.Tooltip("f1:Q", title="F1", format=".4f"),
                alt.Tooltip("precision:Q", title="Precision", format=".4f"),
                alt.Tooltip("recall:Q", title="Recall", format=".4f"),
            ],
        )
        .properties(height=320)
    )


def make_location_summary(prediction_df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        prediction_df.groupby(["location", "lat", "lon"], dropna=False)
        .agg(
            mean_p_rain=("p_rain", "mean"),
            predicted_rain_share=("predicted_label", lambda values: (pd.Series(values) == "Rain").mean()),
            actual_rain_share=("actual_label", lambda values: (pd.Series(values) == "Rain").mean()),
            observation_count=("p_rain", "size"),
        )
        .reset_index()
    )
    summary["predicted_no_rain_share"] = 1.0 - summary["predicted_rain_share"]
    return summary.sort_values(["mean_p_rain", "predicted_rain_share"], ascending=False)


def latest_location_forecast(prediction_df: pd.DataFrame) -> pd.DataFrame:
    latest = (
        prediction_df.sort_values("forecast_date")
        .groupby("location", as_index=False, dropna=False)
        .tail(1)
        .copy()
    )
    return latest.sort_values("p_rain", ascending=False).reset_index(drop=True)


def build_map_figure(map_df: pd.DataFrame, color_col: str, size_col: str, title: str):
    fig = px.scatter_geo(
        map_df,
        lat="lat",
        lon="lon",
        color=color_col,
        size=size_col,
        hover_name="location",
        hover_data={color_col: ":.3f", size_col: ":.3f", "lat": False, "lon": False},
        color_continuous_scale="Tealgrn",
        projection="natural earth",
        title=title,
        labels={
            "mean_p_rain": "Average rain probability",
            "predicted_rain_share": "Predicted rain share",
            "location": "Location",
        },
    )
    fig.update_traces(marker=dict(line=dict(width=0.6, color="white"), opacity=0.88))
    fig.update_geos(fitbounds="locations", visible=False, showcountries=True, countrycolor="rgba(11,57,84,0.12)")
    fig.update_layout(margin=dict(l=0, r=0, t=48, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def render_sidebar(baseline_result: dict, calibrated_result: dict) -> str:
    st.sidebar.title("Weather Prediction Project")
    st.sidebar.metric("Final winner ROC-AUC", f"{baseline_result['test_roc_auc']:.4f}")
    pr_auc = baseline_result.get("test_pr_auc") or 0.7643
    st.sidebar.metric("Final winner PR-AUC", f"{pr_auc:.4f}")
    st.sidebar.metric("Final winner F1", f"{baseline_result['test_f1']:.4f}")
    st.sidebar.metric("Calibrated view", calibrated_result["method_label"])
    section = st.sidebar.radio("Section", ["Presentation", "Model Studio"], index=0)
    return section


def render_presentation_section(
    refinement_summary: dict,
    calibration_summary: dict,
    comparison_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    threshold_profiles: pd.DataFrame,
    raw_curve: pd.DataFrame,
    calibrated_curve: pd.DataFrame,
    robustness_summary: dict,
    rolling_df: pd.DataFrame,
    location_df: pd.DataFrame,
    season_df: pd.DataFrame,
    climate_df: pd.DataFrame,
) -> None:
    render_hero(APP_TITLE, APP_SUBTITLE)
    baseline = refinement_summary["baseline_result"]
    calibrated = calibration_summary["recommended_calibrated"]
    retained_baseline = load_json(str(RETAINED_BASELINE_SUMMARY_PATH))
    story_df = build_official_story_model_df()
    story_ml_df = story_df.loc[story_df["category"] == "Machine learning"].copy()
    story_dl_df = story_df.loc[story_df["category"] == "Deep learning"].copy()
    rolling_f1_std_sample = float(rolling_df["test_f1"].std(ddof=1))
    rolling_roc_std_sample = float(rolling_df["test_roc_auc"].std(ddof=1))
    top_deep = story_dl_df.sort_values(["test_f1", "test_roc_auc"], ascending=[False, False]).iloc[0]
    winner_margin_vs_top_deep = float(baseline["test_f1"]) - float(top_deep["test_f1"])
    cnn_shortlist_row = comparison_df.loc[comparison_df["model_view"] == "cnn_14_dilated"].iloc[0]
    cnn_locked_gap = float(baseline["test_f1"]) - float(cnn_shortlist_row["test_f1"])
    feature_surface_df = pd.DataFrame(
        [
            {
                "Feature surface": "aligned top-25 feature table",
                "Used by": "Logistic Regression, Random Forest, aligned XGBoost",
                "Why it matters": "Keeps the interpretable baseline comparison fair on one compact shared table.",
            },
            {
                "Feature surface": "68-feature hybrid-plus-core winner representation",
                "Used by": "Final CatBoost winner and calibrated winner views",
                "Why it matters": "The strongest retained tabular representation in the final workflow.",
            },
            {
                "Feature surface": "68-feature scaled high-dimensional hybrid representation",
                "Used by": "Dense neural network benchmark",
                "Why it matters": "Lets the static deep benchmark see the same canonical weather drivers in a scaled dense format.",
            },
            {
                "Feature surface": "83-feature geo-context extension",
                "Used by": "Geo-context challenger",
                "Why it matters": "Adds land-strip and zone context to test whether broader location structure improves the winner.",
            },
            {
                "Feature surface": "rolling 68-driver sequence views",
                "Used by": "LSTM, GRU, Attention, CNN",
                "Why it matters": "Turns the same weather drivers into 14- to 21-day temporal sequences for deep challengers.",
            },
            {
                "Feature surface": "non-imputed 35-driver table (train_nan_values / test_nan_values)",
                "Used by": "XGBoost native-NaN benchmark",
                "Why it matters": "Lets sparsity-aware tree splits learn directly from missingness instead of treating imputed values as fully ordinary.",
            },
            {
                "Feature surface": "34-feature pruned shortlist (selected_features_train / test)",
                "Used by": "Tree-model parallel benchmark and dense-network input",
                "Why it matters": "The compact, gain-ranked subset that matched the full hybrid surface within noise on the holdout and helped defend feature parsimony.",
            },
            {
                "Feature surface": "148-feature NCC-imputed full surface (all_features_ncc_imputed_*)",
                "Used by": "Sequential, Wide & Deep, ResNet-style benchmarks",
                "Why it matters": "Provides the static deep networks with a clean fully-imputed table fitted on train only, with zone-aware repair logic preserved.",
            },
        ]
    )
    timeline_df = pd.DataFrame(
        [
            {
                "Notebook": "01 Data Audit",
                "Main job": "Validate coverage, missingness, seasonality, and class balance before modeling.",
                "Retained takeaway": "The problem is chronological, geographically uneven, and not suitable for naive cleaning or random shuffling.",
            },
            {
                "Notebook": "02 Preprocessing and Feature Engineering",
                "Main job": "Define the train-only repair logic and canonical feature surfaces used later by each model family.",
                "Retained takeaway": "The final project uses one unified naming scheme across aligned, hybrid, geo-context, and sequence representations.",
            },
            {
                "Notebook": "03 Exploratory Modeling",
                "Main job": "Compare interpretable, boosted, dense, recurrent, attention, and CNN alternatives.",
                "Retained takeaway": "The winner is credible because it survives strong machine-learning and deep-learning challengers, not just weak baselines.",
            },
            {
                "Notebook": "04 Model Ranking and Final Selection",
                "Main job": "Rank the strongest candidates and decide what stays in the final story.",
                "Retained takeaway": "Logistic Regression stays for interpretability, CatBoost stays as the final classifier, and calibration is tracked as a separate probability view.",
            },
            {
                "Notebook": "05 Model Refinement",
                "Main job": "Lock the threshold, check calibration, and test temporal and segment-level robustness.",
                "Retained takeaway": "Reliability is supported by rolling time windows and subgroup behavior, not by pretending the shared holdout was pristine.",
            },
            {
                "Notebook": "06 Final Model Summary",
                "Main job": "Close the project with the retained recommendation, interpretation, and forecast-facing output.",
                "Retained takeaway": "The clean deployment claim is next-day rainfall forecasting within the observed station network when same-day cross-station context is available.",
            },
        ]
    )
    retained_pair_df = pd.DataFrame(
        [
            {
                "Role": "Interpretable baseline",
                "Model": "Logistic Regression",
                "Feature surface": "aligned top-25 feature table",
                "Threshold": float(retained_baseline["selection_threshold"]),
                "ROC-AUC": float(retained_baseline["holdout_metrics"]["roc_auc"]),
                "F1": float(retained_baseline["holdout_metrics"]["f1"]),
                "Precision": float(retained_baseline["holdout_metrics"]["precision"]),
                "Recall": float(retained_baseline["holdout_metrics"]["recall"]),
            },
            {
                "Role": "Final predictive winner",
                "Model": "CatBoost",
                "Feature surface": "68-feature hybrid-plus-core winner representation",
                "Threshold": float(baseline["selection_threshold"]),
                "ROC-AUC": float(baseline["test_roc_auc"]),
                "F1": float(baseline["test_f1"]),
                "Precision": float(baseline["test_precision"]),
                "Recall": float(baseline["test_recall"]),
            },
        ]
    )
    retained_roles_df = pd.DataFrame(
        [
            {
                "Retained role": "Interpretable baseline",
                "Model": "Logistic Regression",
                "Primary evidence": "Compact aligned table with reproducible behavior and clear benchmark logic.",
                "Feature surface": "aligned top-25 feature table",
            },
            {
                "Retained role": "Final classifier",
                "Model": "CatBoost - Final Hybrid Winner",
                "Primary evidence": "Best holdout F1 among the retained finalists with the cleanest refinement path.",
                "Feature surface": "68-feature hybrid-plus-core winner representation",
            },
            {
                "Retained role": "Probability view",
                "Model": "Climate-Regime Isotonic View",
                "Primary evidence": "Best calibrated probability layer when reliability matters more than the raw class decision.",
                "Feature surface": "68-feature hybrid-plus-core winner representation",
            },
        ]
    )
    locked_shortlist_df = pd.DataFrame(
        [
            {
                "Model": "Temporal CNN - 14-day Dilated",
                "Shortlist role": "Locked deep shortlist entry",
                "Holdout F1": float(cnn_shortlist_row["test_f1"]),
                "Why it stayed visible": "This is the deep model that remained inside the locked late-stage ranking table, even though the final raw CatBoost winner still stayed slightly ahead.",
            },
            {
                "Model": "Geo-context challenger with climate isotonic view",
                "Shortlist role": "Locked ML shortlist entry",
                "Holdout F1": float(comparison_df.loc[comparison_df["model_view"] == "geo_context_challenger", "test_f1"].iloc[0]),
                "Why it stayed visible": "It tests whether richer location context can improve the winner without changing the core forecasting setup.",
            },
            {
                "Model": "Hybrid calibrated climate-regime isotonic",
                "Shortlist role": "Locked probability-reliability view",
                "Holdout F1": float(comparison_df.loc[comparison_df["model_view"] == "hybrid_calibrated_climate_isotonic", "test_f1"].iloc[0]),
                "Why it stayed visible": "It improves probability reliability and stays in the late notebooks as the preferred calibrated view rather than the final raw classifier.",
            },
        ]
    )
    broader_challenger_df = pd.DataFrame(
        [
            {
                "Model": "Temporal LSTM - 14-day Regularized",
                "Family": "Broader cross-family deep field",
                "Holdout F1": float(story_df.loc[story_df["label"] == "Temporal LSTM - 14-day Regularized", "test_f1"].iloc[0]),
                "Why it still matters": "It led the broader deep-learning screen and shows that temporal sequence models came very close even though the locked late-stage shortlist kept the CNN variant.",
            },
            {
                "Model": "Temporal GRU - 21-day Deeper Stack",
                "Family": "Broader cross-family deep field",
                "Holdout F1": float(story_df.loc[story_df["label"] == "Temporal GRU - 21-day Deeper Stack", "test_f1"].iloc[0]),
                "Why it still matters": "It confirms that the LSTM result was not a one-off recurrent model artifact.",
            },
            {
                "Model": "Dense Neural Net - 192-128-64 Tanh",
                "Family": "Broader cross-family deep field",
                "Holdout F1": float(story_df.loc[story_df["label"] == "Dense Neural Net - 192-128-64 Tanh", "test_f1"].iloc[0]),
                "Why it still matters": "It shows that the final recommendation was also challenged by a static dense deep benchmark, not only by temporal sequence models.",
            },
        ]
    )
    report_shortlist_df = comparison_df[
        ["rank", "display_label", "test_f1", "test_roc_auc", "recommendation"]
    ].rename(
        columns={
            "rank": "Rank",
            "display_label": "Shortlisted model",
            "test_f1": "Holdout F1",
            "test_roc_auc": "Holdout ROC-AUC",
            "recommendation": "Final reading",
        }
    )

    presentation_page = st.sidebar.radio(
        "Page",
        [
            "Project Story",
            "01 Data Audit",
            "02 Preprocessing",
            "03 Cross-Family Search",
            "04 Final Decision",
            "05 Calibration and Robustness",
            "06 Interpretation and Forecast",
        ],
        index=0,
    )

    if presentation_page == "Project Story":
        render_section_header(
            "Executive Readout",
            "The workflow follows the final notebooks and report: audit, preprocessing, cross-family search, ranking, refinement, calibration, robustness, and final recommendation.",
        )
        render_highlight_cards(
            [
                ("Retained models", "2 core models", "The final workflow retains Logistic Regression for interpretability and CatBoost for the operational classifier."),
                ("Final winner", f"CatBoost {baseline['test_f1']:.4f} F1", "This stays ahead of every retained challenger on the final holdout classification story."),
                ("Broader deep field leader", f"LSTM +{winner_margin_vs_top_deep:.4f} behind", "LSTM led the broader cross-family deep screen, while the locked late-stage shortlist kept the CNN variant."),
                ("Probability layer", f"{calibrated['test_brier']:.4f} Brier", "Calibration is preserved as a separate reliability view, not confused with the final classifier."),
                ("Cross-family agreement", "PR-AUC 0.72 - 0.77", "Six independent model families landed in the same narrow band, evidence of a dataset-level plateau."),
            ]
        )
        st.markdown(
            "The project is built around a clear modeling argument. "
            "The notebooks first show why rainfall forecasting in this dataset is difficult: missingness is structured, stations are uneven, and time order matters. "
            "From there the project builds shared feature surfaces, tests multiple model families, and only then narrows to the retained models."
        )
        st.markdown(
            "That retained-model logic is the backbone of the report. Logistic Regression stays because it anchors the task with a transparent benchmark. "
            "CatBoost stays because it gives the best overall final classification result with a clean refinement path. "
            "The climate-regime isotonic layer stays as the probability-reliability view, while the broader deep challengers remain part of the evidence rather than being erased from the story."
        )
        st.markdown(
            "The late-stage shortlist is narrower than the broader cross-family leaderboard. In the final ranking notebooks, the locked comparison ladder keeps the raw CatBoost winner, "
            "the Temporal CNN variant, the geo-context challenger, and the calibrated climate-regime view visible together. LSTM and GRU remain important because they led the wider deep-learning search."
        )
        left, right = st.columns([1.1, 0.9])
        with left:
            st.markdown("#### Official retained recommendation")
            st.dataframe(retained_pair_df, use_container_width=True, hide_index=True)
        with right:
            st.markdown("#### Notebook-to-report traceability")
            st.dataframe(timeline_df, use_container_width=True, hide_index=True)
        with st.expander("Saved `.pkl` bundles used in Model Studio"):
            try:
                showcase_df = build_model_studio_table(load_model_catalog())
                st.dataframe(format_model_studio_table(showcase_df), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.warning(f"The saved Model Studio bundles could not be opened in this environment: {exc}")

    if presentation_page == "01 Data Audit":
        render_section_header(
            "Audit Before Modeling",
            "The audit established why the project could not rely on naive cleaning or random train-test shuffling: missingness was structured, coverage was geographically uneven, and the target was imbalanced.",
        )
        render_simple_figure_row(
            [
                (
                    "Chronological Train/Test Split per Location",
                    CHRONOLOGICAL_SPLIT_PATH,
                    "Earlier rows train, later rows test.",
                ),
                (
                    "5-Fold TimeSeriesSplit Cross-Validation",
                    TIMESERIES_SPLIT_PATH,
                    "Each fold tests on data later than its training window.",
                ),
            ]
        )
        render_highlight_cards(
            [
                ("Missingness pattern", "Structured, not random", "Sunshine, evaporation, cloud, and related fields carried most of the repair burden."),
                ("Station coverage", "Broad but uneven", "Some stations contribute much more support than others, so location cannot be ignored."),
                ("Target balance", "Rain is the minority class", "Accuracy alone would overstate performance, so the notebooks emphasize ROC-AUC, F1, precision, and recall."),
                ("Time structure", "Chronological forecasting problem", "Coverage shifts across years, so later data cannot be shuffled into earlier model fitting."),
            ]
        )
        rainclass_left, rainclass_right = st.columns([1,2])
        with rainclass_right:
            render_simple_figure(
                "The Variable-Level Burden Was Uneven",
                MISSING_BAR_PATH,
                "Missing values by variable",
            )

        with rainclass_left:
            render_simple_figure(
                "RainTomorrow Was Not a Balanced Target",
                CLASS_IMBALANCE_PATH,
                "Class balance in the rain target"
            )
          
        render_annotation_grid(
            [
                (
                    "Why the audit mattered for the final winner",
                    "The CatBoost winner inherits this audit logic directly: it keeps location active, preserves missingness memory, and respects chronology instead of pretending the dataset is IID.",
                ),
                (
                    "Why the audit mattered for the retained baseline",
                    "The aligned Logistic baseline matters because it answers the fairness question: can a compact, more interpretable surface remain competitive before the richer hybrid representation takes over?",
                ),
            ]
        )

        render_section_header(
            "How Concentrated Was the Missingness?",
            "The figures below show why missingness had to be handled carefully instead of solved by row deletion.",
        )
        row1_left, row1_right = st.columns([1, 1.5])
        with row1_left:
            render_simple_figure(
                "Most Rows Carried Only a Handful of Gaps",
                MISSING_VALUES_PIE_PATH,
                "Share of rows by number of simultaneous missing values",
            )
        with row1_right:
            render_simple_figure(
                "Some Stations Are Missing Entire Sensor Families",
                MISSING_SENSORS_HEATMAP_PATH,
                "Variables completely absent per station (red = absent)",
            )
        row_loc_left, row_loc_center, row_loc_right = st.columns([1,4,1])
        with row_loc_center:
            render_simple_figure(
                "Stations with shorter records",
                OBS_YEARS_PER_LOCATION,
                "Observation Coverage per Location",
            )

            
        # Row 2: observation coverage + smaller geographic map
        row2_left, row2_center, row2_right = st.columns([1, 5, 1])
        with row2_center:
            st.markdown("#### Geography of weather stations")
            df_locs = pd.read_csv(LOCATIONS_METADATA_PATH)
            df_locs = df_locs.sort_values(by='elevation', ascending=True)
            df_locs['elevation_m'] = df_locs['elevation'].astype(str) + ' m'
            df_locs['lat_str'] = df_locs['lat'].astype(str)
            df_locs['lon_str'] = df_locs['lon'].astype(str)
            df_locs['marker_size'] = 5 + (df_locs['elevation'] ** 0.5) * 0.8
            fig = px.scatter_map(
                df_locs,
                lat="lat",
                lon="lon",
                color="elevation",
                color_continuous_scale="Earth",
                size="marker_size",
                size_max=18,
                opacity=0.7,
                hover_name="location",
                hover_data={
                    "elevation_m": True,
                    "lat_str": True,
                    "lon_str": True,
                    "elevation": False,
                    "lat": False,
                    "lon": False,
                    "marker_size": False,
                },
                zoom=2.8,
                center={"lat": -28, "lon": 143},
                height=500,
            )
            fig.update_traces(
                hovertemplate="<b>%{hovertext}</b><br>elevation: %{customdata[0]}<br>latitude: %{customdata[1]}<br>longitude: %{customdata[2]}<extra></extra>"
            )
            fig.update_layout(
                map_style="carto-positron",
                margin={"r": 0, "t": 0, "l": 0, "b": 0},
                coloraxis_colorbar=dict(title="Elevation (m)"),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Hover for elevation, latitude and longitude. MountGinini and NorfolkIsland appear as climate outliers.")



    if presentation_page == "02 Preprocessing":
        render_section_header(
            "Preprocessing and Feature Surfaces",
            "Notebook 2 defines the shared feature surfaces used by the final models. The chronological split is fixed first, then every repair step is learned only from the training side.",
        )
        render_highlight_cards(
            [
                ("Split", "Before preprocessing", "No future rows inform repair, scaling, tuning, or calibration."),
                ("Repair", "Donor + regime fallback", "Correlated gaps are repaired locally before using broader fallbacks."),
                ("Memory", "Missingness indicators", "Absence can carry signal when sensors fail in structured ways."),
                ("Surface", "68 hybrid features", "Weather levels, change terms, geography, regime, lags, and interactions."),
            ]
        )
        render_simple_figure_row(
            [
                (
                    "Missingness Behaved Like Signal",
                    MNAR_BOXPLOTS_PATH,
                    "MNAR-oriented boxplots",
                ),
                (
                    "Correlated Missingness Guided Repair",
                    MISSINGNESS_CORR_PATH,
                    "Missingness correlation structure",
                ),
            ]
        )
        render_simple_figure_row(
            [
                (
                    "Engineered Differences Captured Instability",
                    DIFF_FEATURES_BOXPLOTS_PATH,
                    "Engineered difference features",
                ),
                (
                    "Humidity and Rainfall Worked Together",
                    HUMIDITY_RAINFALL_SCATTER_PATH,
                    "Humidity and rainfall interaction view",
                ),
            ]
        )
        render_annotation_grid(
            [
                (
                    "Plot 1: missingness behaved like signal",
                    "The distributions shift when values are missing, so a blank cell was not treated as random noise. Missingness indicators preserve that information for the final CatBoost surface.",
                ),
                (
                    "Plot 2: correlated gaps guided repair",
                    "Sunshine, evaporation, cloud, and related sensors tend to disappear together. That is why repair uses station, day, month, and climate-zone context instead of one national median.",
                ),
                (
                    "Plot 3: engineered differences captured instability",
                    "Change features summarize movement in humidity, pressure, temperature, and wind. They help the model read unstable weather patterns, not only the current level.",
                ),
                (
                    "Plot 4: humidity and rainfall worked together",
                    "Rain risk is strongest when moisture signals reinforce each other. Recent rainfall, high humidity, and cloud-related variables describe the same short-term rain mechanism from different angles.",
                ),
            ]
        )
        
        render_section_header(
            "How We Filled the Gaps Without Inventing Signal",
            "Zone-aware imputation kept repairs local where the data supported it, with medians computed from training data only.",
        )
        render_highlight_cards(
            [
                ("Step 1", "Daily NCC-zone median", "Same day, same climate regime."),
                ("Step 2", "Monthly NCC-zone median", "Train-only fallback."),
                ("Step 3", "Zone 8 -> Zone 7 proxy", "MountGinini exception."),
                ("Discipline", "Train-set medians only", "No leakage into holdout."),
            ]
        )
                # --- NCC Climate Map Embed ---
        st.subheader("Official NCC Climate Zone Map")

        # Use an iframe to display the external website
        # Note: Some gov sites block iframes, but this one usually works
        components.iframe(
            "https://arcg.is/11Lnjr3", 
            height=700, 
            scrolling=True
        )

        ncc_left, ncc_center, ncc_right = st.columns([1, 5, 1])
        with ncc_center:
            render_simple_figure(
                "Why NCC Zones Mattered for Imputation",
                NCC_RAIN_FISCAL_PATH,
                "Rain seasonality by NCC zone",
            )
        render_simple_figure(
                "Zone-Level Rain Intensity Check",
                NCC_ZONE8_PROXY_PATH,
                "Rain intensity distribution by NCC zone",
            ) 

        pad_left, year_col, pad_center, wind_col, pad_right = st.columns([1, 3, 1, 3, 1])
        with year_col:
            render_simple_figure(
                "Day-of-Year as a Circular Feature",
                DAY_OF_YEAR_CIRCULAR_PATH,
                "Sin/cos encoding so 31 December is adjacent to 1 January."
            )
        with wind_col:
            render_simple_figure(
                "Wind Direction as Circular x/y",
                WIND_CIRCULAR_PATH,
                "Sin/cos encoding so 359° and 0° (N) are adjacent."
            )
        render_annotation_grid(
            [
                (
                    "Aligned top-25 surface",
                    "A compact, interpretable benchmark surface for Logistic Regression.",
                ),
                (
                    "68-feature hybrid winner surface",
                    "The final CatBoost surface combines weather levels, change terms, missingness memory, geography, and climate regime.",
                ),
                (
                    "Scaled dense-network surface",
                    "Static neural models use a scaled table so optimization is stable.",
                ),
                (
                    "Sequence surface",
                    "Temporal models receive lagged windows without changing the chronological split.",
                ),
            ]
        )

        st.markdown("#### Canonical feature-surface map")
        st.dataframe(feature_surface_df, use_container_width=True, hide_index=True)

    if presentation_page == "03 Cross-Family Search":
        render_section_header(
            "Cross-Family Search",
            "Notebook 3 and the integrated ranking work in notebook 4 show that the final winner survived a credible field. Metrics focus on rain-class usefulness rather than raw accuracy.",
        )
        render_highlight_cards(
            [
                ("Best ML final classifier", f"{baseline['test_f1']:.4f}", "The final CatBoost winner leads the saved machine-learning field on holdout F1."),
                ("Broader DL field leader", f"{top_deep['test_f1']:.4f}", f"{top_deep['label']} leads the wider deep-learning screen before the late-stage shortlist narrows."),
                ("Retained baseline", f"{retained_baseline['holdout_metrics']['f1']:.4f}", "The aligned Logistic model remains the interpretable benchmark in the retained workflow."),
                ("Probability quality", f"{calibrated['test_brier']:.4f} Brier", "The calibrated view improves reliability without replacing the raw winner as the main classifier."),
            ]
        )
        ml_col, dl_col = st.columns(2)
        with ml_col:
            st.markdown("#### Machine-learning field")
            st.altair_chart(build_model_studio_chart(story_ml_df), use_container_width=True)

        with dl_col:
            st.markdown("#### Deep-learning field")
            st.altair_chart(build_model_studio_chart(story_dl_df), use_container_width=True)

        render_annotation_grid(
            [
                (
                    "Different models used different feature surfaces on purpose",
                    "The later notebooks make this explicit: baseline models, boosted-tree models, static deep models, and sequence models were not forced onto one artificial preprocessing recipe.",
                ),
                (
                    "Why the deep models still matter",
                    "LSTM, GRU, Attention, and CNN are retained as evidence because they show the winner was challenged by models that can exploit temporal structure rather than only static tabular signals.",
                ),
                (
                    "Why accuracy is not the main metric",
                    "No-rain days dominate the target, so accuracy can look good while missing rain. PR-AUC, F1, precision, and recall keep the evaluation centered on the minority rain class.",
                ),
                (
                    "Same forecast question, fair surfaces",
                    "The comparison is aligned by chronology, holdout logic, and threshold protocol. Each model family still receives the preprocessing surface it can use correctly.",
                ),
            ]
        )
        with st.expander("Open the integrated cross-family comparison table"):
            st.dataframe(format_model_studio_table(story_df), use_container_width=True, hide_index=True)

        render_section_header(
            "How We Pruned the Feature Space",
            "Backward feature pruning on a full XGBoost surface, validated with mutual information.",
        )
        prun_left, prun_right = st.columns([1,1])
        with prun_left:
            render_simple_figure(
                "XGBoost Feature Gains",
                FEATURE_IMPORTANCES_XGB_PATH,
                "Humidity 3pm, dewpoint spread, rainfall, sunshine, wind gust, cloud 3pm.",
            )
        with prun_right:
            render_simple_figure(
                "Mutual Information with Rain Target",
                MUTUAL_INFORMATION_PATH,
                "Same shortlist of top features confirmed independently.",
            )

            # Before/After pruning comparison — shows overfitting reduction
            st.markdown("##### Model Stability: Cross-Validation Results (5-fold TimeSeriesSplit)")
            pruning_compare_df = pd.DataFrame(
                [
                    {"Stage": "Initial Tuning", "Features": 158, "Mean F1 (CV)": 0.6691, "Std Deviation": 0.0115},
                    {"Stage": "Post-Pruning", "Features": 35, "Mean F1 (CV)": 0.6706, "Std Deviation": 0.0072}
                ]
            )
            st.dataframe(
                pruning_compare_df.style.format({
                    "F1 (train)": "{:.4f}",
                    "F1 (test)": "{:.4f}",
                    "Train − Test gap": "{:.4f}",
                }),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "After removing redundant and low-gain features, mean CV F1 stays stable while fold-to-fold variation drops. "
                "This is the overfitting check: the model relies less on noisy redundancy and more on stable meteorological drivers."
            )

        render_simple_figure_row(
            [
                (
                    "Redundant Pairs Removed",
                    CORR_TEMP_MAXTEMP_PATH,
                    "MaxTemp vs. Temp3pm correlate at over 0.98.",
                ),
                (
                    "Feature-Target Correlation per Köppen Zone",
                    KOPPEN_CORR_FEAT_TARGET_PATH,
                    "Predictive power depends on the climate zone.",
                ),
            ]
        )

        render_section_header(
            "Deep Learning Architectures",
            "Static and temporal neural networks tested on the same workflow.",
        )
        render_highlight_cards(
            [
                ("Sequential Dense", "4 layers + BN + Dropout", "EarlyStopping on val_auc_pr."),
                ("Wide & Deep", "Linear + dense branch", "Marginal + higher-order interactions."),
                ("ResNet-style", "Skip connections", "Residual links on the scaled surface."),
                ("Temporal models", "LSTM / GRU / Attention / CNN", "Rolling windows over the 68-feature core."),
            ]
        )
        dnn_r, dnn_c = st.columns([1.2, 1])
        with dnn_c:
            render_simple_figure(
                "Sequential DNN training curve",
                DNN_LOSS_CURVE_PATH,
                "Train and validation loss converge cleanly, no overfitting drift.",
            )
        with dnn_r:
            render_simple_figure(
                "Dense Network Epoch Improvement",
                PR_AUC_PER_EPOCH_PATH,
                "Loss and validation discrimination improve together before reaching a plateau."
            )
        render_annotation_grid(
            [
                (
                    "Epoch improvement",
                    "The loss curve shows optimization progress, while the PR-AUC curve shows whether rain-class ranking improves across epochs.",
                ),
                (
                    "Overfitting response",
                    "Training and validation curves stay close rather than separating sharply. That supports the decision to stop at the plateau instead of adding more epochs or complexity.",
                ),
            ]
        )

        render_section_header(
            "Cross-Checks: Tree Models on the Pruned Non-Imputed Surface",
            "XGBoost and CatBoost handle NaNs natively, so we tested both on the 35-feature unimputed table.",
        )
        render_highlight_cards(
            [
                ("XGBoost (pruned, non-imputed)", "PR-AUC 0.7395", "ROC-AUC 0.8853, F1 0.6509."),
                ("CatBoost (pruned, non-imputed)", "PR-AUC 0.7504", "ROC-AUC 0.8922, F1 0.6744."),
                ("Deployed CatBoost (hybrid 68)", "PR-AUC 0.7643", "ROC-AUC 0.9016, F1 0.6853."),
                ("Reading", "Lighter alternative", "Smaller model, similar score: viable but not better."),
            ]
        )

        render_section_header(
            "Unsupervised Clustering Side Check",
            "",
        )
        render_simple_figure(
                    "HCA Clustering vs. Target Distribution",
                    HCA_CLUSTERS_PATH,
                    "Cluster-then-predict gave no advantage over the global supervised model. We keep clustering as evidence that supervised learning is the right framing here.",
        )

        render_section_header(
            "All Parallel-Tested Models — Performance Overview",
            "Same chronological holdout, same threshold protocol, different model families and feature surfaces.",
        )
        parallel_models_df = pd.DataFrame(
            [
                {"Model": "CatBoost (hybrid 68 features)", "Surface": "Hybrid imputed", "PR-AUC": 0.7643, "ROC-AUC": 0.9016, "F1 (rain)": 0.6853, "Recall (rain)": 0.7510},
                {"Model": "Temporal CNN — 14-day dilated", "Surface": "Sequence 68", "PR-AUC": float('nan'), "ROC-AUC": 0.8971, "F1 (rain)": 0.6824, "Recall (rain)": 0.7415},
                {"Model": "Temporal LSTM — 14-day", "Surface": "Sequence 68", "PR-AUC": float('nan'), "ROC-AUC": 0.9013, "F1 (rain)": 0.6836, "Recall (rain)": float('nan')},
                {"Model": "Temporal GRU — 21-day", "Surface": "Sequence 68", "PR-AUC": float('nan'), "ROC-AUC": 0.9015, "F1 (rain)": 0.6826, "Recall (rain)": float('nan')},
                {"Model": "Temporal Attention", "Surface": "Sequence 68", "PR-AUC": float('nan'), "ROC-AUC": 0.9016, "F1 (rain)": 0.6796, "Recall (rain)": 0.7629},
                {"Model": "Dense neural network", "Surface": "Scaled hybrid 68", "PR-AUC": float('nan'), "ROC-AUC": 0.8995, "F1 (rain)": 0.6659, "Recall (rain)": float('nan')},
                {"Model": "Sequential dense (alternate branch)", "Surface": "Scaled all 148", "PR-AUC": 0.7426, "ROC-AUC": 0.8870, "F1 (rain)": 0.6700, "Recall (rain)": 0.7400},
                {"Model": "Wide & Deep", "Surface": "Scaled all 148", "PR-AUC": 0.7329, "ROC-AUC": float('nan'), "F1 (rain)": float('nan'), "Recall (rain)": float('nan')},
                {"Model": "ResNet-style", "Surface": "Scaled all 148", "PR-AUC": 0.7213, "ROC-AUC": float('nan'), "F1 (rain)": float('nan'), "Recall (rain)": float('nan')},
                {"Model": "XGBoost (pruned, non-imputed)", "Surface": "Pruned 35 non-imputed", "PR-AUC": 0.7395, "ROC-AUC": 0.8853, "F1 (rain)": 0.6509, "Recall (rain)": 0.7882},
                {"Model": "CatBoost (pruned, non-imputed)", "Surface": "Pruned 35 non-imputed", "PR-AUC": 0.7504, "ROC-AUC": 0.8922, "F1 (rain)": 0.6744, "Recall (rain)": 0.7062},
                {"Model": "Logistic Regression (baseline)", "Surface": "Aligned top-25", "PR-AUC": float('nan'), "ROC-AUC": 0.8620, "F1 (rain)": 0.6300, "Recall (rain)": 0.6858},
            ]
        )
        st.dataframe(
            parallel_models_df.style.format({
                "PR-AUC": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "F1 (rain)": "{:.4f}",
                "Recall (rain)": "{:.4f}",
            }, na_rep="—"),
            use_container_width=True,
            hide_index=True,
        )
        render_annotation_grid(
            [
                (
                    "Performance differences are small",
                    "PR-AUC stays roughly between 0.72 and 0.77 across very different families and preprocessing approaches.",
                ),
                (
                    "The limit is in the dataset, not the model",
                    "We treated missingness, geography, seasonality, scaling, pruning, and imputation in many different ways and reached the same ceiling. Future improvements need richer input data, not a more sophisticated learner.",
                ),
            ]
        )

    if presentation_page == "04 Final Decision":
        render_section_header(
            "Ranking, Retained Models, and Why They Stayed",
            "A compact view of the retained model choice.",
        )
        render_highlight_cards(
            [
                ("Baseline", "Logistic Regression", "Transparent benchmark."),
                ("Classifier", "CatBoost raw winner", "Operational decision."),
                ("Probability layer", calibrated["method_label"], "Reliability view."),
                ("Deep challenger", "Temporal CNN", f"{cnn_locked_gap:.4f} F1 gap."),
            ]
        )
        st.altair_chart(build_model_ranking_chart(comparison_df), use_container_width=True)
        render_simple_figure_row(
            [
                (
                    "Saved Best-Model Comparison",
                    BEST_MODEL_COMPARISON_FIGURE_PATH,
                    "Final saved model comparison",
                ),
                (
                    "Final Winner Threshold Curve",
                    FINAL_WINNER_THRESHOLD_FIGURE_PATH,
                    "Threshold sweep for the retained CatBoost winner",
                ),
            ]
        )
        with st.expander("Retained roles and shortlist tables"):
            left, right = st.columns(2)
            with left:
                st.markdown("#### Retained roles")
                st.dataframe(retained_roles_df, use_container_width=True, hide_index=True)
            with right:
                st.markdown("#### Locked refinement shortlist")
                st.dataframe(locked_shortlist_df, use_container_width=True, hide_index=True)
        with st.expander("Shortlist used in the report and late notebooks"):
            st.dataframe(report_shortlist_df, use_container_width=True, hide_index=True)
        with st.expander("Broader cross-family challengers retained as evidence"):
            st.dataframe(broader_challenger_df, use_container_width=True, hide_index=True)
        with st.expander("Two machine-learning and two deep-learning `.pkl` bundles used in Model Studio"):
            try:
                showcase_df = build_model_studio_table(load_model_catalog())
                showcase_ml_df = showcase_df.loc[showcase_df["category"] == "Machine learning"].copy()
                showcase_dl_df = showcase_df.loc[showcase_df["category"] == "Deep learning"].copy()
                bundle_cols = st.columns(2)
                with bundle_cols[0]:
                    st.markdown("**Saved machine-learning bundles**")
                    st.dataframe(format_model_studio_table(showcase_ml_df), use_container_width=True, hide_index=True)
                with bundle_cols[1]:
                    st.markdown("**Saved deep-learning bundles**")
                    st.dataframe(format_model_studio_table(showcase_dl_df), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.warning(f"The saved Model Studio bundles could not be opened in this environment: {exc}")

        render_section_header(
            "Tuning the Decision Threshold to the Operational Cost",
            "Precision and recall move in opposite directions as the threshold changes.",
        )
        # Centered, narrower image column so the single threshold plot does not span the full width.
        thr_left, thr_center, thr_right = st.columns([1, 2, 1])
        with thr_center:
            st.markdown("#### Precision, Recall, and F1 Trade Off Along the Curve")
            if THRESHOLD_PR_F1_PATH.exists():
                st.image(
                    str(THRESHOLD_PR_F1_PATH),
                    caption="Precision, recall, and F1 as a function of the decision threshold",
                    use_container_width=True,
                )
            else:
                st.warning(f"Missing figure: {THRESHOLD_PR_F1_PATH.name}")
            st.caption("Missing rain carries a higher operational cost than an extra warning.")

    if presentation_page == "05 Calibration and Robustness":
        render_section_header(
            "Calibration and Robustness",
            "Probability reliability and segment stability. This page is designed to be read one plot group at a time.",
        )
        raw = calibration_summary["uncalibrated"]
        precision_row = threshold_profiles.loc[threshold_profiles["selection_metric"] == "precision"].iloc[0]
        recall_row = threshold_profiles.loc[threshold_profiles["selection_metric"] == "recall"].iloc[0]
        f1_row = threshold_profiles.loc[threshold_profiles["selection_metric"] == "f1"].iloc[0]
        render_highlight_cards(
            [
                ("Raw winner Brier", f"{raw['test_brier']:.4f}", "The raw classifier is best for the Rain versus No rain decision, but not for reliability."),
                ("Recommended calibrated Brier", f"{calibrated['test_brier']:.4f}", "The climate-regime isotonic view is the preferred probability-quality layer."),
                ("Rolling F1 mean", f"{rolling_df['test_f1'].mean():.4f}", "Average F1 across the four expanding future-looking windows."),
                ("Rolling F1 spread", f"{rolling_f1_std_sample:.4f}", "Sample standard deviation from the saved rolling windows used in the final notebook wording."),
            ]
        )
        chart_data = pd.concat(
            [
                calibration_chart(raw_curve, "Final raw winner"),
                calibration_chart(calibrated_curve, "Climate-regime isotonic view"),
                pd.DataFrame({"mean_predicted_probability": [0.0, 1.0], "observed_frequency": [0.0, 1.0], "view": ["Ideal reference", "Ideal reference"]}),
            ],
            ignore_index=True,
        )
        chart = (
            alt.Chart(chart_data)
            .mark_line(point=True)
            .encode(
                x=alt.X("mean_predicted_probability:Q", title="Mean predicted probability"),
                y=alt.Y("observed_frequency:Q", title="Observed rain frequency"),
                color=alt.Color("view:N", title="Calibration view"),
                tooltip=["view", "mean_predicted_probability", "observed_frequency"],
            )
            .properties(height=320)
        )
        st.markdown("#### 1. Reliability curve")
        st.altair_chart(chart, use_container_width=True)
        st.caption(
            "Read this against the diagonal: a reliable probability model should make predicted probabilities match observed rain frequency. "
            "The raw winner remains the classifier, while the calibrated view is used when the percentage itself matters."
        )
        render_highlight_cards(
            [
                ("Balanced threshold", f"{float(f1_row['threshold']):.2f}", f"Holdout F1 at this locked threshold: {float(f1_row['test_f1']):.4f}"),
                ("Precision profile", f"{float(precision_row['threshold']):.2f}", f"Rain precision rises to {float(precision_row['test_precision']):.4f}"),
                ("Recall profile", f"{float(recall_row['threshold']):.2f}", f"Rain recall rises to {float(recall_row['test_recall']):.4f}"),
            ]
        )
        st.markdown("#### 2. Threshold and rolling-window stability")
        st.altair_chart(build_robustness_time_chart(rolling_df), use_container_width=True)
        st.caption(
            "The rolling windows answer the overfitting question at the time level: the final result should not depend on one lucky split."
        )
        st.markdown("#### 3. Season and climate-regime stability")
        left, right = st.columns(2)
        with left:
            st.altair_chart(build_segment_bar_chart(season_df, "Season-level F1"), use_container_width=True)
            st.caption("Season-level F1.")
        with right:
            st.altair_chart(build_segment_bar_chart(climate_df, "Climate-regime F1"), use_container_width=True)
            st.caption("Climate-regime F1.")
        st.markdown("#### 4. Location-level robustness")
        st.altair_chart(build_location_robustness_chart(location_df), use_container_width=True)
        st.caption(
            f"Rolling mean ROC-AUC {rolling_df['test_roc_auc'].mean():.4f}; rolling mean F1 {rolling_df['test_f1'].mean():.4f}."
        )
        render_annotation_grid(
            [
                (
                    "What robustness means here",
                    "The model does not need every segment to be identical. It needs to avoid collapsing in a specific season, climate regime, location group, or later time window.",
                ),
                (
                    "What it does not prove",
                    "These checks cover stations represented in the archive. A completely new station or newer live data would need to pass through the same pipeline and be validated again.",
                ),
            ]
        )
        st.markdown("#### 5. Saved calibration figures")
        render_simple_figure_row(
            [
                (
                    "Calibration Method Comparison",
                    CALIBRATION_METHOD_COMPARISON_PATH,
                    "Which calibration layer worked best",
                ),
                (
                    "Reliability Curves",
                    RELIABILITY_CURVES_PATH,
                    "Probability quality after calibration",
                ),
            ]
        )
        render_simple_figure_row(
            [
                (
                    "Rolling Windows",
                    ROBUSTNESS_TIME_WINDOWS_FIGURE_PATH,
                    "Future-window stability",
                ),
                (
                    "Climate Regimes",
                    ROBUSTNESS_CLIMATE_FIGURE_PATH,
                    "Regime-level robustness",
                ),
                (
                    "Locations",
                    ROBUSTNESS_LOCATION_FIGURE_PATH,
                    "Station-level robustness",
                ),
            ]
        )

        render_section_header(
            "Reliability Was Not Just a Property of the Final Winner",
            "Independent XGBoost calibration check.",
        )
        render_simple_figure_row(
            [
                (
                    "Before Calibration",
                    CALIBRATION_BEFORE_PATH,
                    "Reliability curve before isotonic calibration",
                ),
                (
                    "After Calibration",
                    CALIBRATION_AFTER_PATH,
                    "Reliability curve after isotonic calibration",
                ),
            ]
        )
        st.caption("The raw model handles the decision; the calibrated view handles probability reliability.")

    if presentation_page == "06 Interpretation and Forecast":
        winner_bundle = load_model_bundle("final_hybrid_baseline_raw")
        winner_forecast_df = latest_location_forecast(winner_bundle["prediction_frame"])
        winner_locations = sorted(winner_forecast_df["location"].dropna().astype(str).unique().tolist())
        winner_default_location = preferred_location(winner_locations)
        render_section_header(
            "Forecast and Interpretation",
            "Forecast output plus interpretability figures.",
        )
        map_location = st.selectbox(
            "Forecast location",
            winner_locations,
            index=winner_locations.index(winner_default_location) if winner_default_location in winner_locations else 0,
            key="presentation_reference_location",
        )
        map_focus_df = winner_forecast_df.loc[winner_forecast_df["location"].astype(str) == map_location].copy()
        map_focus = map_focus_df.iloc[0] if not map_focus_df.empty else None

        render_highlight_cards(
            [
                ("Location", map_location, "Selected station for the saved forecast view."),
                (
                    "Prediction",
                    str(map_focus["predicted_label"]) if map_focus is not None else "n/a",
                    "Final CatBoost winner decision for the saved forecast day.",
                ),
                (
                    "Rain probability",
                    percent(map_focus["p_rain"]) if map_focus is not None else "n/a",
                    "Probability assigned to rain tomorrow.",
                ),
                (
                    "Forecast day",
                    str(map_focus["forecast_date_label"]) if map_focus is not None else "n/a",
                    "Next saved forecast date for the selected station.",
                ),
            ]
        )
        map_col, detail_col = st.columns([1.25, 1.0])
        with map_col:
            fig = build_map_figure(
                winner_forecast_df.dropna(subset=["lat", "lon"]),
                color_col="p_rain",
                size_col="p_rain",
                title="Final CatBoost winner: saved tomorrow rain probability by location",
            )
            fig.update_traces(
                marker=dict(line=dict(width=0.9, color="white"), opacity=0.92),
                selector=dict(mode="markers"),
            )
            fig.update_coloraxes(colorscale=[[0.0, "#eef2ea"], [0.45, "#8ab7b1"], [1.0, "#173848"]])
            st.plotly_chart(fig, use_container_width=True)
        with detail_col:
            if map_focus is not None:
                st.altair_chart(build_day_probability_chart(winner_forecast_df, map_location), use_container_width=True)
            else:
                st.warning("No saved forecast row was found for the selected location.")
        st.caption(
            "Saved CatBoost forecast export from the project data. More recent predictions require new observations to pass through the same preprocessing and feature pipeline before scoring."
        )

        st.divider()
        st.markdown("#### Why The Winner Is Believable")
        top_features = shap_df.head(5).copy()
        render_highlight_cards(
            [
                (
                    str(row["feature"]).replace("_", " ").title(),
                    f"{float(row['mean_abs_shap']):.3f}",
                    "Mean absolute SHAP contribution in the final winner.",
                )
                for _, row in top_features.iterrows()
            ]
        )
        image_cols = st.columns(3)
        for column, title, path in [
            (image_cols[0], "Global SHAP bar", SHAP_BAR_PATH),
            (image_cols[1], "SHAP beeswarm", SHAP_BEESWARM_PATH),
            (image_cols[2], "SHAP waterfall", SHAP_WATERFALL_PATH),
        ]:
            if path.exists():
                column.image(str(path), caption=title, use_container_width=True)
            else:
                column.warning(f"Missing figure: {path.name}")

        st.caption("The dominant signals are meteorologically plausible.")
        render_annotation_grid(
            [
                (
                    "How to read the SHAP bar",
                    "The bar plot is the global ranking: larger mean absolute SHAP values mean the feature moved predictions more often across the holdout rows.",
                ),
                (
                    "How to read the middle SHAP plot",
                    "The beeswarm shows direction and spread. Points to the rain side increase predicted rain risk; color shows whether the feature value is high or low for that row.",
                ),
                (
                    "How to read the waterfall",
                    "The waterfall explains one saved forecast by adding feature effects on top of the baseline probability until the final prediction is reached.",
                ),
                (
                    "Which SHAP evidence this page shows",
                    "These SHAP figures explain the final CatBoost winner. Earlier boosted-tree challenger work also used SHAP, especially the integrated XGBoost branch, but SHAP was not produced for every model family.",
                ),
            ]
        )
        if INTEGRATED_XGB_SHAP_PATH.exists():
            with st.expander("Earlier boosted-tree SHAP cross-check"):
                render_simple_figure(
                    "Integrated XGBoost SHAP summary",
                    INTEGRATED_XGB_SHAP_PATH,
                    "Supporting challenger evidence from the broader boosted-tree study. The final explanation above remains the CatBoost winner.",
                )
        with st.expander("Top SHAP feature table"):
            st.dataframe(format_shap_table(shap_df.head(12)), use_container_width=True, hide_index=True)


def render_prediction_section() -> None:
    st.title("Model Studio")
    st.caption(
        "Locked model bundles, saved evidence, and forecast outputs. The map uses saved project forecasts, not live weather ingestion."
    )
    bundles = load_model_catalog()
    model_df = build_model_studio_table(bundles)
    bundle_map = {bundle["model_key"]: bundle for bundle in bundles}
    reference_bundle = bundle_map["final_hybrid_baseline_raw"]
    reference_forecast_df = latest_location_forecast(reference_bundle["prediction_frame"])
    render_highlight_cards(
        [
            ("Selected bundles", str(len(model_df)), "Two machine-learning and two deep-learning models."),
            ("Machine learning", str(int((model_df["category"] == "Machine learning").sum())), "The strongest saved machine-learning pair."),
            ("Deep learning", str(int((model_df["category"] == "Deep learning").sum())), "The strongest saved deep-learning pair."),
            ("Forecast-ready bundles", str(int(model_df["forecast_capability"].sum())), "Per-location forecast tables are available only where the project saved them."),
        ]
    )
    st.altair_chart(build_model_studio_chart(model_df), use_container_width=True)
    with st.expander("Four-model comparison table"):
        st.dataframe(format_model_studio_table(model_df), use_container_width=True, hide_index=True)

    control_model, control_location = st.columns([1.2, 1.0])
    model_key = control_model.selectbox(
        "Saved model bundle",
        MODEL_STUDIO_ORDER,
        format_func=lambda key: bundle_map[key]["label"],
    )
    selected = bundle_map[model_key]
    metrics = selected["metrics"]
    prediction_frame = selected.get("prediction_frame")
    forecast_ready = bool(selected.get("forecast_capability")) and isinstance(prediction_frame, pd.DataFrame) and not prediction_frame.empty

    forecast_df = reference_forecast_df.copy()
    forecast_context_label = f"Reference map from {reference_bundle['label']}"
    chosen_location = ""
    focus_row = None
    if forecast_ready:
        forecast_df = latest_location_forecast(prediction_frame)
        forecast_context_label = selected["label"]
    locations = sorted(forecast_df["location"].dropna().astype(str).unique().tolist())
    default_location = preferred_location(locations)
    default_location_index = locations.index(default_location) if default_location in locations else 0
    chosen_location = control_location.selectbox(
        "Location",
        locations,
        index=default_location_index if locations else 0,
        key=f"model_studio_location_{model_key}",
    )
    focus_row_df = forecast_df.loc[forecast_df["location"].astype(str) == chosen_location].copy()
    focus_row = focus_row_df.iloc[0] if not focus_row_df.empty else None

    render_highlight_cards(
        [
            ("Selected model", selected["label"], selected["description"]),
            ("Model family", selected["category"], selected["selection_role"]),
            ("Feature surface", f"{selected['feature_count']} features", selected["feature_set_name"].replace("_", " ")),
            ("Decision threshold", f"{selected['threshold']:.2f}", selected["threshold_label"]),
        ]
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Holdout ROC-AUC", f"{metrics['test_roc_auc']:.4f}")
    m2.metric("Holdout F1", f"{metrics['test_f1']:.4f}")
    m3.metric("Precision", f"{metrics['test_precision']:.4f}")
    m4.metric("Recall", f"{metrics['test_recall']:.4f}")

    tab_profile, tab_evidence, tab_forecast = st.tabs(["Model Profile", "Saved Evidence", "Forecast Explorer"])

    with tab_profile:
        render_section_header(
            "Saved Model Profile",
            "Short profile for the selected bundle.",
        )
        render_story_pills(
            [
                selected["category"],
                selected["selection_role"],
                humanize_selection_basis(str(selected["selection_basis"])),
            ]
        )
        if "winner_gap" in selected:
            gap = selected["winner_gap"]
            render_highlight_cards(
                [
                    ("Gap to final winner (F1)", f"{gap['f1_gap']:+.4f}", "Negative values mean the benchmark stayed below the final CatBoost winner."),
                    ("Gap to final winner (ROC-AUC)", f"{gap['roc_auc_gap']:+.4f}", "A small gap means the challenger stayed close on ranking quality."),
                    ("Gap to final winner (Precision)", f"{gap['precision_gap']:+.4f}", "Precision trade-off relative to the retained winner."),
                    ("Gap to final winner (Recall)", f"{gap['recall_gap']:+.4f}", "Recall trade-off relative to the retained winner."),
                ]
            )
        with st.expander("Feature preview"):
            st.dataframe(
                pd.DataFrame({"Feature preview": selected.get("feature_preview", [])}),
                use_container_width=True,
                hide_index=True,
            )
        with st.expander("Technical detail snapshot"):
            detail_df = pd.DataFrame(
                [{"Detail": key.replace("_", " ").title(), "Value": json.dumps(value) if isinstance(value, (dict, list)) else str(value)} for key, value in selected.get("details", {}).items()]
            )
            st.dataframe(detail_df, use_container_width=True, hide_index=True)

    with tab_evidence:
        render_section_header(
            "Saved Evidence",
            "Archived project figures only.",
        )
        render_bundle_figure_gallery(selected.get("figures", []))
        if not selected.get("figures"):
            st.info(
                "This bundle is carried mainly as a forecast-ready comparison view. The project kept forecast exports for it, "
                "but no extra figure gallery was bundled."
            )

    with tab_forecast:
        if not forecast_ready:
            render_section_header(
                "Forecast Explorer",
                f"No location table for this bundle; map uses {reference_bundle['label']}.",
            )
        else:
            render_section_header(
                "Forecast Explorer",
                "Saved per-location forecast table.",
            )
        render_highlight_cards(
            [
                ("Map source", forecast_context_label, "The geographic forecast view comes from the saved forecast table currently feeding the map."),
                ("Location", chosen_location, "The selected location for the tomorrow forecast view."),
                ("Forecast", str(focus_row["predicted_label"]) if focus_row is not None else "n/a", "Saved rain/no-rain decision for the selected station."),
                ("Rain probability", percent(focus_row["p_rain"]) if focus_row is not None else "n/a", "Probability assigned to rain tomorrow."),
            ]
        )
        render_highlight_cards(
            [
                ("Forecast day", str(focus_row["forecast_date_label"]) if focus_row is not None else "n/a", "The next saved forecast date in the active map source."),
                ("No-rain probability", percent(focus_row["p_no_rain"]) if focus_row is not None else "n/a", "Complementary probability assigned to no rain."),
            ]
        )
        fig = build_map_figure(
            forecast_df.dropna(subset=["lat", "lon"]),
            color_col="p_rain",
            size_col="p_rain",
            title=f"{forecast_context_label}: tomorrow rain probability by location",
        )
        fig.update_traces(
            marker=dict(line=dict(width=0.9, color="white"), opacity=0.92),
            selector=dict(mode="markers"),
        )
        fig.update_coloraxes(colorscale=[[0.0, "#eef2ea"], [0.45, "#8ab7b1"], [1.0, "#173848"]])
        st.plotly_chart(fig, use_container_width=True)
        left, right = st.columns([1.1, 1.2])
        with left:
            if focus_row is not None:
                st.caption(f"{chosen_location}: {focus_row['predicted_label']} on {focus_row['forecast_date_label']}.")
            else:
                st.warning("No forecast row was found for the selected location.")
        with right:
            st.altair_chart(build_day_probability_chart(forecast_df, chosen_location), use_container_width=True)
        st.caption(
            "For more recent days, the same workflow must be rerun with newly collected observations: preprocessing, feature engineering, model scoring, and calibration."
        )
        with st.expander("Saved forecast table behind the map"):
            forecast_table = forecast_df[["location", "forecast_date_label", "p_rain", "p_no_rain", "predicted_label"]].copy()
            forecast_table["p_rain"] = forecast_table["p_rain"].map(percent)
            forecast_table["p_no_rain"] = forecast_table["p_no_rain"].map(percent)
            forecast_table = forecast_table.rename(
                columns={
                    "location": "Location",
                    "forecast_date_label": "Forecast day",
                    "p_rain": "Rain probability",
                    "p_no_rain": "No-rain probability",
                    "predicted_label": "Predicted outcome",
                }
            )
            st.dataframe(forecast_table, use_container_width=True, hide_index=True)


def main() -> None:
    inject_theme()
    try:
        refinement_summary = load_json(str(REFINEMENT_SUMMARY_PATH))
        calibration_summary = load_json(str(CALIBRATION_SUMMARY_PATH))
    except Exception as exc:
        st.error("The app could not load the retained project artifacts.")
        st.exception(exc)
        return

    section = render_sidebar(refinement_summary["baseline_result"], calibration_summary["recommended_calibrated"])
    if section == "Presentation":
        comparison_df = load_csv(str(MODEL_COMPARISON_PATH))
        shap_df = load_csv(str(SHAP_IMPORTANCE_PATH))
        threshold_profiles = load_csv(str(THRESHOLD_PROFILES_PATH))
        raw_curve = load_csv(str(RAW_CURVE_PATH))
        calibrated_curve = load_csv(str(CALIBRATED_CURVE_PATH))
        robustness_summary = load_json(str(ROBUSTNESS_SUMMARY_PATH))
        rolling_df = load_csv(str(ROBUSTNESS_TIME_WINDOWS_PATH))
        location_df = load_csv(str(ROBUSTNESS_LOCATION_PATH))
        season_df = load_csv(str(ROBUSTNESS_SEASON_PATH))
        climate_df = load_csv(str(ROBUSTNESS_CLIMATE_PATH))
        render_presentation_section(
            refinement_summary,
            calibration_summary,
            comparison_df,
            shap_df,
            threshold_profiles,
            raw_curve,
            calibrated_curve,
            robustness_summary,
            rolling_df,
            location_df,
            season_df,
            climate_df,
        )
    else:
        render_prediction_section()


if __name__ == "__main__":
    main()
