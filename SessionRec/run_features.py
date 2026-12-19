"""
Automated Feature Engineering وحفظ الناتج لـ Person 3.  شغّليه من فولدر المشروع:  python run_features.py
"""
from pathlib import Path

import pandas as pd
from src import eda
from src.feature_engineering import auto_feature_engineering, list_new_features

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA = PROCESSED_DIR / "clicks-sample-cleaned.csv"
df = eda.prepare(eda.read_dataset(DATA))

events, sess = auto_feature_engineering(df)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
events.to_csv(PROCESSED_DIR / "features_events.csv", index=False)
sess.to_csv(PROCESSED_DIR / "features_sessions.csv", index=False)

print("New features:", list_new_features(df, events))
print("Saved: data/processed/features_events.csv , features_sessions.csv")
