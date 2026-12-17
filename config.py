import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
MODEL_DIR = os.path.join(BASE_DIR, "models")
INPUT_DIR = os.path.join(BASE_DIR, "input_logs")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_reports")
LOG_DIR = os.path.join(BASE_DIR, "logs")

DATASET_PATH = os.path.join(DATASET_DIR, "training_data.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "ft_transformer.pth")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")
CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.json")

# Training CSV must contain these eight numeric feature columns and "label".
FEATURE_COLUMNS = [
    "login_anomaly",
    "unusual_time",
    "device_trust",
    "network_risk",
    "resource_risk",
    "behavior_score",
    "data_transfer_risk",
    "threatiq_score",
]
TARGET_COLUMN = "label"

RANDOM_STATE = 42
TEST_SIZE = 0.20
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001
D_TOKEN = 64
N_HEADS = 4
N_LAYERS = 3
DROPOUT = 0.1

ALPHA = 0.6
BETA = 0.4

for folder in [DATASET_DIR, MODEL_DIR, INPUT_DIR, OUTPUT_DIR, LOG_DIR]:
    os.makedirs(folder, exist_ok=True)
