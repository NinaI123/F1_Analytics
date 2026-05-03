"""
train_model.py — Run this ONCE, offline, AFTER data_builder.py has finished.
Loads f1_training_data.csv, trains an XGBoost Regressor on all of it,
and saves 5 files to disk:

    lap_model.pkl          — the trained XGBoost model
    compound_encoder.pkl   — LabelEncoder for tyre compound
    driver_encoder.pkl     — LabelEncoder for driver abbreviation
    gp_encoder.pkl         — LabelEncoder for Grand Prix name
    lap_feature_cols.pkl   — ordered list of feature column names

Usage:
    python train_model.py

This script is never imported by the web app. It's a one-time offline tool.
"""

import pandas as pd
import joblib
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

CSV_PATH     = "f1_training_data.csv"
FEATURE_COLS = [
    "Year", "GrandPrix", "Driver",
    "LapNumber", "Stint", "Compound", "TyreLife",
    "SpeedI1", "SpeedI2", "SpeedFL",
    "AirTemp", "Humidity", "TrackTemp",
]
TARGET_COL   = "LapTime"


def train():
    # ── 1. Load data ──────────────────────────────────────────────────────────
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"Training data not found at '{CSV_PATH}'. Run data_builder.py first."
        )

    print(f"Loading {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)

    print(f"  {len(df):,} laps")
    print(f"  {df['Year'].nunique()} seasons  |  "
          f"{df['GrandPrix'].nunique()} GPs  |  "
          f"{df['Driver'].nunique()} drivers")

    # ── 2. Encode categorical columns ────────────────────────────────────────
    # These encoders MUST be the same objects used at prediction time.
    compound_enc = LabelEncoder()
    driver_enc   = LabelEncoder()
    gp_enc       = LabelEncoder()

    df["Compound"]  = compound_enc.fit_transform(df["Compound"].str.upper())
    df["Driver"]    = driver_enc.fit_transform(df["Driver"].str.upper())
    df["GrandPrix"] = gp_enc.fit_transform(df["GrandPrix"])

    print(f"\n  Compound classes : {list(compound_enc.classes_)}")
    print(f"  Driver classes   : {list(driver_enc.classes_)}")
    print(f"  GP classes       : {list(gp_enc.classes_)[:8]} ...")

    # ── 3. Train/test split ───────────────────────────────────────────────────
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n  Train rows: {len(X_train):,}  |  Test rows: {len(X_test):,}")

    # ── 4. Train ──────────────────────────────────────────────────────────────
    # Baseline: Random Forest (kept for MAE comparison)
    print("\n[Baseline] Training Random Forest for MAE comparison ...")
    rf_baseline = RandomForestRegressor(
        n_estimators=100, n_jobs=-1, random_state=42, verbose=0
    )
    rf_baseline.fit(X_train, y_train)
    rf_mae = mean_absolute_error(y_test, rf_baseline.predict(X_test))
    print(f"  Random Forest MAE : {rf_mae:.3f} seconds")
    del rf_baseline  # free memory before XGBoost training

    # XGBoost — faster training, better generalisation on tabular data
    print("\n[XGBoost] Training XGBRegressor ...")
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=42,
        verbosity=1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,          # print loss every 50 rounds
    )

    # ── 5. Evaluate ───────────────────────────────────────────────────────────
    xgb_mae = mean_absolute_error(y_test, model.predict(X_test))
    print(f"\n  Random Forest MAE : {rf_mae:.3f} seconds")
    print(f"  XGBoost MAE       : {xgb_mae:.3f} seconds")
    improvement = rf_mae - xgb_mae
    sign = "+" if improvement > 0 else ""
    print(f"  Improvement       : {sign}{improvement:.3f} seconds "
          f"({'better' if improvement > 0 else 'worse than RF'})")

    # ── 6. Save everything ────────────────────────────────────────────────────
    joblib.dump(model,        "lap_model.pkl")
    joblib.dump(compound_enc, "compound_encoder.pkl")
    joblib.dump(driver_enc,   "driver_encoder.pkl")
    joblib.dump(gp_enc,       "gp_encoder.pkl")
    joblib.dump(FEATURE_COLS, "lap_feature_cols.pkl")

    print("\nSaved:")
    for fname in ["lap_model.pkl", "compound_encoder.pkl",
                  "driver_encoder.pkl", "gp_encoder.pkl", "lap_feature_cols.pkl"]:
        size_mb = os.path.getsize(fname) / 1_000_000
        print(f"  {fname}  ({size_mb:.1f} MB)")

    print("\nDone. The web app is ready to predict.")


if __name__ == "__main__":
    train()
