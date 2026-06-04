from pathlib import Path


# Base directory.
BASE_DIR = Path(__file__).resolve().parents[2]

# Folder structure.
DATA_DIR = BASE_DIR / "data"
EXTERNAL_DIR = DATA_DIR / "external"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "reports" / "figures"

# Automatically create local runtime folders if they do not exist.
for folder in [RAW_DIR, PROCESSED_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Raw data.
RAW_BASE = RAW_DIR / "weatherAUS.csv"
TRAIN_RAW = RAW_DIR / "train_raw.csv"
TEST_RAW = RAW_DIR / "test_raw.csv"

# Processed data.
TRAIN_CLEAN = PROCESSED_DIR / "train_clean.csv"
TEST_CLEAN = PROCESSED_DIR / "test_clean.csv"

# All features, without imputation or scaling.
TRAIN_ALL_FEATURES = PROCESSED_DIR / "train_all_features.csv"
TEST_ALL_FEATURES = PROCESSED_DIR / "test_all_features.csv"

# Final scaled data.
TRAIN_FINAL = PROCESSED_DIR / "train_final.csv"
TEST_FINAL = PROCESSED_DIR / "test_final.csv"

# Legacy model paths.
MODEL_XGB = MODELS_DIR / "model_xgb.json"
SCALER = MODELS_DIR / "scaler.pkl"

# Phase 1 MLOps paths.
PHASE1_BASELINE_DIR = MODELS_DIR / "phase1_baseline"
PHASE1_MODEL_ARTIFACT = PHASE1_BASELINE_DIR / "logistic_baseline.joblib"
PHASE1_METADATA_PATH = PHASE1_BASELINE_DIR / "metadata.json"
PHASE1_SAMPLE_INPUT_PATH = PHASE1_BASELINE_DIR / "sample_input.json"
RAIN_MODEL_DATASET_ALIGNED = PROCESSED_DIR / "rain_model_dataset_aligned.csv"
ALIGNED_TOP25_FEATURES = PROCESSED_DIR / "ines_selected_top25_features_aligned.txt"

# Global parameters.
RANDOM_STATE = 42
PHASE1_DEFAULT_THRESHOLD = 0.58
TARGET_COLUMN = "rain_tomorrow"
DATE_COLUMN = "date"
