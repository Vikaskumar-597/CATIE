import logging
import os
from datetime import datetime
from config import LOG_DIR

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "catie.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

def log_info(message):
    logging.info(message)

def log_error(message):
    logging.exception(message)

def current_timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, float(value)))
