import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
MLFLOW_DB_PATH = os.path.join(PROJECT_ROOT, "mlflow.db")

DEFAULT_DATA_PATH = os.path.join(DATA_DIR, "criteo_sample.parquet")
BEST_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "best_model.pkl")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")
REFERENCE_STATS_PATH = os.path.join(ARTIFACTS_DIR, "reference_stats.json")
INFERENCE_LOG_PATH = os.path.join(ARTIFACTS_DIR, "inference_logs.jsonl")

CRITEO_HF_REPO = "criteo/CriteoClickLogs"
CRITEO_HF_PARTITION = (
    "data/day=2015-02-15/part-00015-99c339d5-fbac-4110-9dcf-75453a61a5c1.c000.snappy.parquet"
)

TARGET_COLUMN = "label"
NUMERIC_FEATURES = [f"integer_feature_{i}" for i in range(1, 14)]
CATEGORICAL_FEATURES = [f"categorical_feature_{i}" for i in range(1, 27)]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

HASH_DIM = 512
RANDOM_STATE = 42
DEFAULT_BID_CPM = 2.50
