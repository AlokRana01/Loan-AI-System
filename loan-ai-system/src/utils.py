import pandas as pd
import os
from datetime import datetime

HISTORY_PATH = "data/history.csv"

def save_prediction(data_dict):
    data_dict["timestamp"] = datetime.now()

    if not os.path.exists(HISTORY_PATH):
        df = pd.DataFrame([data_dict])
    else:
        df = pd.read_csv(HISTORY_PATH)
        df = pd.concat([df, pd.DataFrame([data_dict])], ignore_index=True)

    df.to_csv(HISTORY_PATH, index=False)

def load_history():
    if os.path.exists(HISTORY_PATH):
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame()