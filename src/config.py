from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

DATASET_PATH = DATA_DIR / "drone_security_dataset.csv"
MODEL_PATH = MODEL_DIR / "drone_rf_model.joblib"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.txt"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"

CLASS_NAMES = ["normal", "cyber_anomaly", "environment_anomaly"]

FEATURE_COLUMNS = [
    "gps_speed",
    "gps_jump_distance",
    "command_rate",
    "packet_loss",
    "signal_strength",
    "gyro_variance",
    "accel_variance",
    "battery_drain_rate",
    "wind_estimate",
    "temperature",
]

RANDOM_STATE = 42
