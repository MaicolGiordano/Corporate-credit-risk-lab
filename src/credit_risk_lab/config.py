from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = PROJECT_ROOT/ "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_PATH = RAW_DATA_DIR / "5year.arff"
EXPLORED_DATA_PATH = PROCESSED_DATA_DIR / "data_explored.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR /"data_processed.csv"

#Target column
TARGET_COLUMN = "class"

#Model path
MODEL_DIR = PROJECT_ROOT/ "models"

#Metrics path
METRICS_DIR = PROJECT_ROOT / "outputs"

#Constants
RANDOM_STATE = 42
TEST_SIZE = 0.2


