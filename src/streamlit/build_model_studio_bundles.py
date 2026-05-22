from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WINNER_DIR = PROJECT_ROOT / "models" / "final_winner_package"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
BUNDLE_DIR = WINNER_DIR / "streamlit_model_bundles"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_bundle(bundle: dict) -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    target = BUNDLE_DIR / f"{bundle['model_key']}.pkl"
    with target.open("wb") as handle:
        pickle.dump(bundle, handle)


def catboost_bundle() -> dict:
    summary = read_json(WINNER_DIR / "final_hybrid_refinement_summary.json")
    result = summary["baseline_result"]
    feature_names = json.loads(result["feature_names"])
    return {
        "model_key": "final_hybrid_baseline_raw",
        "label": "CatBoost - Final Hybrid Winner",
        "category": "Machine learning",
        "selection_role": "Final classification winner",
        "algorithm": "CatBoost",
        "description": (
            "The retained winner on the 68-feature hybrid weather table. "
            "It is the strongest overall classification model kept in the project."
        ),
        "selection_basis": summary["selection_basis"],
        "threshold": float(result["selection_threshold"]),
        "threshold_label": "Final classification threshold",
        "feature_set_name": "hybrid_regime_keep_location_plus_core",
        "feature_count": int(result["feature_count"]),
        "feature_preview": feature_names[:12],
        "metrics": {
            "test_roc_auc": float(result["test_roc_auc"]),
            "test_f1": float(result["test_f1"]),
            "test_precision": float(result["test_precision"]),
            "test_recall": float(result["test_recall"]),
        },
        "details": {
            "selection_scheme": result["selection_scheme"],
            "selection_support": int(result["selection_support"]),
            "test_support": int(result["test_support"]),
            "params": json.loads(result["params"]),
        },
        "storyline": [
            "Retained as the strongest overall rain-vs-no-rain classifier in the final project flow.",
            "Uses the richer hybrid weather representation rather than the compact aligned shortlist.",
            "Streamlit reads a saved bundle and a locked forecast table instead of refitting the model.",
        ],
        "figures": [
            {
                "title": "Global SHAP importance",
                "path": str(FIGURES_DIR / "fig_54_final_hybrid_shap_bar.png"),
                "note": "Shows the features that matter most in the retained winner.",
            },
            {
                "title": "Winner threshold profile",
                "path": str(FIGURES_DIR / "fig_68_final_winner_threshold_curve.png"),
                "note": "Shows how the locked decision threshold was chosen for the final winner.",
            },
            {
                "title": "Temporal robustness",
                "path": str(FIGURES_DIR / "fig_63_robustness_time_windows.png"),
                "note": "Confirms the winner stayed stable across moving chronological windows.",
            },
        ],
        "prediction_frame": None,
        "prediction_csv": "models/final_winner_package/robustness_holdout_predictions.csv",
        "forecast_capability": True,
    }


def retuned_climate_bundle() -> dict:
    winner_summary = read_json(WINNER_DIR / "final_hybrid_refinement_summary.json")
    winner_result = winner_summary["baseline_result"]
    refinement_df = pd.read_csv(WINNER_DIR / "final_hybrid_refinement_results.csv")
    row = refinement_df.loc[refinement_df["candidate"] == "baseline_retuned_climate_isotonic"].iloc[0]
    feature_names = json.loads(row["feature_names"])
    return {
        "model_key": "baseline_retuned_climate_isotonic",
        "label": "CatBoost - Retuned Climate-Isotonic Benchmark",
        "category": "Machine learning",
        "selection_role": "Saved ML calibration-side benchmark",
        "algorithm": "CatBoost with climate-regime isotonic calibration",
        "description": (
            "A locked CatBoost plus climate-regime isotonic benchmark kept in Streamlit as an importable "
            "machine-learning comparison bundle. It supports the calibration and refinement discussion without "
            "claiming to be the sole official non-winning ML shortlist entry."
        ),
        "selection_basis": "validation_first_plus_time_aware_calibration_check",
        "threshold": float(row["selection_threshold"]),
        "threshold_label": "Calibrated classification threshold",
        "feature_set_name": "hybrid_regime_keep_location_plus_core",
        "feature_count": int(row["feature_count"]),
        "feature_preview": feature_names[:12],
        "metrics": {
            "test_roc_auc": float(row["test_roc_auc"]),
            "test_f1": float(row["test_f1"]),
            "test_precision": float(row["test_precision"]),
            "test_recall": float(row["test_recall"]),
        },
        "details": {
            "variant_family": row["variant_family"],
            "selection_scheme": row["selection_scheme"],
            "selection_support": int(row["selection_support"]),
            "test_support": int(row["test_support"]),
            "time_series_oof_splits": int(row["time_series_oof_splits"]),
            "params": json.loads(row["params"]),
        },
        "winner_gap": {
            "roc_auc_gap": float(row["test_roc_auc"]) - float(winner_result["test_roc_auc"]),
            "f1_gap": float(row["test_f1"]) - float(winner_result["test_f1"]),
            "precision_gap": float(row["test_precision"]) - float(winner_result["test_precision"]),
            "recall_gap": float(row["test_recall"]) - float(winner_result["test_recall"]),
        },
        "storyline": [
            "This saved CatBoost calibration-side bundle stays close to the final winner and supports the reliability discussion.",
            "The late notebooks separate this from the narrower locked refinement shortlist instead of treating it as the one definitive non-winning ML alternative.",
            "Streamlit loads it as a locked `.pkl` benchmark instead of rerunning any calibration workflow live.",
        ],
        "figures": [
            {
                "title": "Calibration method comparison",
                "path": str(FIGURES_DIR / "fig_69_calibration_method_comparison.png"),
                "note": "Shows how the calibration family changed probability quality across candidate methods.",
            },
            {
                "title": "Reliability curves",
                "path": str(FIGURES_DIR / "fig_70_reliability_curves.png"),
                "note": "Compares how close the calibrated probability views stayed to observed rain frequencies.",
            },
            {
                "title": "Best saved model comparison",
                "path": str(FIGURES_DIR / "fig_67_best_model_comparison.png"),
                "note": "Puts the top saved late-stage variants on one visual footing.",
            },
        ],
        "prediction_frame": None,
        "forecast_capability": False,
    }


def sequence_bundle(
    model_key: str,
    label: str,
    algorithm: str,
    summary_name: str,
    role_note: str,
) -> dict:
    summary = read_json(WINNER_DIR / summary_name)
    best = summary["best_result"]
    figures = []
    for title, key, note in [
        ("Learning curve", "learning_curve", "Training and validation loss across epochs."),
        ("Threshold sweep", "threshold_curve", "Validation threshold search used to lock the decision rule."),
        ("Winner comparison", "winner_comparison", "Direct comparison against the retained final CatBoost winner."),
    ]:
        path = summary["figure_paths"].get(key)
        if path:
            figures.append({"title": title, "path": str(path), "note": note})

    detail_keys = [
        "lookback",
        "hidden_size",
        "num_layers",
        "dropout",
        "learning_rate",
        "batch_size",
        "weight_decay",
        "best_epoch",
        "stop_epoch",
        "sequence_train_support",
        "sequence_validation_support",
        "sequence_test_support",
    ]
    details = {key: best[key] for key in detail_keys if key in best}

    return {
        "model_key": model_key,
        "label": label,
        "category": "Deep learning",
        "selection_role": "Saved deep benchmark",
        "algorithm": algorithm,
        "description": role_note,
        "selection_basis": summary["selection_basis"],
        "threshold": float(best["validation_threshold"]),
        "threshold_label": "Validation-selected threshold",
        "feature_set_name": summary["feature_set_name"],
        "feature_count": int(summary["feature_count"]),
        "feature_preview": [
            "Shared 68-feature hybrid weather surface",
            "14- to 21-day temporal context",
            "Sequence-aware probability scoring",
        ],
        "metrics": {
            "test_roc_auc": float(best["test_roc_auc"]),
            "test_f1": float(best["test_f1"]),
            "test_precision": float(best["test_precision"]),
            "test_recall": float(best["test_recall"]),
        },
        "details": details,
        "winner_gap": {
            "roc_auc_gap": float(next(value for key, value in best.items() if key.endswith("_roc_auc_gap"))),
            "f1_gap": float(next(value for key, value in best.items() if key.endswith("_f1_gap"))),
            "precision_gap": float(next(value for key, value in best.items() if key.endswith("_precision_gap"))),
            "recall_gap": float(next(value for key, value in best.items() if key.endswith("_recall_gap"))),
        },
        "storyline": [
            "Preserved as one of the strongest archived deep-learning challengers in the project.",
            "Shown in Streamlit as a locked benchmark bundle with saved metrics and figures.",
            "Not executed live in the app, which keeps the presentation fast and reproducible.",
        ],
        "figures": figures,
        "prediction_frame": None,
        "forecast_capability": False,
    }


def build_manifest(bundles: list[dict]) -> dict:
    return {
        "bundle_dir": "models/final_winner_package/streamlit_model_bundles",
        "model_order": [bundle["model_key"] for bundle in bundles],
        "models": [
            {
                "model_key": bundle["model_key"],
                "label": bundle["label"],
                "category": bundle["category"],
                "selection_role": bundle["selection_role"],
                "bundle_path": f"models/final_winner_package/streamlit_model_bundles/{bundle['model_key']}.pkl",
            }
            for bundle in bundles
        ],
    }


def main() -> None:
    bundles = [
        catboost_bundle(),
        retuned_climate_bundle(),
        sequence_bundle(
            model_key="lstm_context_14_regularized",
            label="Temporal LSTM - 14-day Regularized",
            algorithm="Temporal LSTM",
            summary_name="lstm_summary.json",
            role_note=(
                "The strongest saved deep-learning benchmark in the final archive. "
                "It stays close to the final CatBoost winner while using explicit temporal memory."
            ),
        ),
        sequence_bundle(
            model_key="gru_context_21_deep",
            label="Temporal GRU - 21-day Deeper Stack",
            algorithm="Temporal GRU",
            summary_name="gru_summary.json",
            role_note=(
                "A second strong recurrent benchmark that extends the temporal lookback and depth. "
                "It remained competitive but still slightly below the final CatBoost winner."
            ),
        ),
    ]
    for bundle in bundles:
        save_bundle(bundle)

    manifest = build_manifest(bundles)
    (BUNDLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
