from pathlib import Path

# BASE DIRECTORY (The root of the project)
# This finds the directory where this config file is located
BASE_DIR = Path(__file__).resolve().parent.parent

# FOLDER STRUCTURE
DATA_DIR = BASE_DIR / "data"
EXTERNAL_DIR = DATA_DIR / "external"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "reports/figures"

# Automatically create folders if they don't exist
for folder in [RAW_DIR, PROCESSED_DIR, MODELS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# FILE PATHS (GLOBAL VARIABLES)

# --- Raw Data (The source) ---
RAW_BASE = RAW_DIR / "weatherAUS.csv"
TRAIN_RAW = RAW_DIR / "train_raw.csv"
TEST_RAW = RAW_DIR / "test_raw.csv"

# --- Processed Data (After cleaning) ---
TRAIN_CLEAN = PROCESSED_DIR / "train_clean.csv"
TEST_CLEAN = PROCESSED_DIR / "test_clean.csv"

# --- all features, without imputation, no scaling ---
TRAIN_ALL_FEATURES = PROCESSED_DIR / "train_all_features.csv"
TEST_ALL_FEATURES = PROCESSED_DIR / "test_all_features.csv"

# --- Final Scaled Data (Ready for the model) ---
TRAIN_FINAL = PROCESSED_DIR / "train_final.csv"
TEST_FINAL = PROCESSED_DIR / "test_final.csv"

# --- Models ---
MODEL_XGB = MODELS_DIR / "model_xgb.json"
SCALER = MODELS_DIR / "scaler.pkl"

# GLOBAL PARAMETERS (To ensure consistency across notebooks)
RANDOM_STATE = 42