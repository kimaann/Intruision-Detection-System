from pathlib import Path

# -----------------------------
# 1. Konfigurasi
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "archive"
SAMPLE_FRAC = 1.0
TEST_SIZE = 0.2
RANDOM_STATE = None
TARGET_COL = "Label"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_PATH = MODEL_DIR / "rf_cicddos2019.pkl"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Kolom yang sebaiknya dibuang agar tidak leakage / tidak stabil
DROP_COLS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "SimillarHTTP",
    "Unnamed: 0",
    "source_file"
}
