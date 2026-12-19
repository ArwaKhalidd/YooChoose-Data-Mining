"""
Automated Feature Engineering وحفظ الناتج لـ Person 3.  شغّليه من فولدر المشروع:  python run_features.py
"""
from pathlib import Path

import pandas as pd
from src import eda
from src.feature_engineering import auto_feature_engineering, list_new_features

DATA = Path("C:/Users/sh111/OneDrive/Documents/GitHub/YooChoose-Data-Mining/data/processed/clicks-sample-cleaned.csv")
df = eda.prepare(eda.read_dataset(DATA))

events, sess = auto_feature_engineering(df)
Path("data/processed").mkdir(parents=True, exist_ok=True) 
events.to_csv("data/processed/features_events.csv", index=False)
sess.to_csv("data/processed/features_sessions.csv", index=False)

print("New features:", list_new_features(df, events))
print("Saved: data/processed/features_events.csv , features_sessions.csv")
