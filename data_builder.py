"""
data_builder.py — Run this ONCE, offline, to build the training dataset.
Loops every season (2020-2026), every race, every driver and collects lap
data + weather into a single CSV: f1_training_data.csv

Usage:
    python data_builder.py

This script is never imported by the web app. It's a one-time offline tool.
"""

import fastf1 as f1
import pandas as pd
import os

OUTPUT_CSV  = "f1_training_data.csv"
YEARS       = range(2020, 2026)   # inclusive of 2025, exclusive of 2026
CACHE_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

# Valid lap time window — covers every current F1 circuit (seconds)
MIN_LAP_TIME = 60
MAX_LAP_TIME = 300


def attach_weather(driver_laps: pd.DataFrame, weather_data: pd.DataFrame) -> pd.DataFrame:
    """Attach the nearest weather reading to each lap by LapStartTime."""
    weather_rows = []
    for _, lap in driver_laps.iterrows():
        if pd.isna(lap.get("LapStartTime")):
            weather_rows.append({"AirTemp": None, "Humidity": None, "TrackTemp": None})
            continue
        idx = (weather_data["Time"] - lap["LapStartTime"]).abs().argmin()
        w   = weather_data.iloc[idx]
        weather_rows.append({
            "AirTemp":   w["AirTemp"],
            "Humidity":  w["Humidity"],
            "TrackTemp": w["TrackTemp"],
        })
    return pd.DataFrame(weather_rows)


def process_session(session, year: int, gp_name: str) -> list[pd.DataFrame]:
    """Extract per-driver lap DataFrames from a loaded session."""
    try:
        weather_data = session.weather_data[["Time", "AirTemp", "Humidity", "TrackTemp"]]
    except Exception as e:
        print(f"    No weather data: {e}")
        return []

    collected = []
    drivers   = session.laps["Driver"].dropna().unique()

    for driver in drivers:
        try:
            driver_laps = session.laps.pick_driver(driver)

            df = driver_laps[[
                "LapNumber", "LapTime", "Stint", "Compound",
                "TyreLife", "SpeedI1", "SpeedI2", "SpeedFL", "LapStartTime",
            ]].copy()

            df["LapTime"] = df["LapTime"].dt.total_seconds()

            weather_df = attach_weather(df, weather_data)
            merged     = pd.concat([df.reset_index(drop=True), weather_df.reset_index(drop=True)], axis=1)
            merged.drop(columns=["LapStartTime"], inplace=True)

            merged["Driver"]    = driver
            merged["GrandPrix"] = gp_name
            merged["Year"]      = year

            # Drop rows with any missing value in key columns
            merged.dropna(subset=[
                "LapTime", "Compound", "Stint", "TyreLife",
                "SpeedI1", "SpeedI2", "SpeedFL",
                "AirTemp", "Humidity", "TrackTemp",
            ], inplace=True)

            # Filter out safety-car laps, in-laps, out-laps by time bounds
            merged = merged[
                (merged["LapTime"] >= MIN_LAP_TIME) &
                (merged["LapTime"] <= MAX_LAP_TIME)
            ]

            if not merged.empty:
                collected.append(merged)

        except Exception as e:
            print(f"    Error processing driver {driver}: {e}")

    return collected


def build_training_data():
    os.makedirs(CACHE_PATH, exist_ok=True)
    f1.Cache.enable_cache(CACHE_PATH)

    all_frames = []
    total_sessions = 0
    failed_sessions = 0

    for year in YEARS:
        print(f"\n{'='*55}")
        print(f"  Season: {year}")
        print(f"{'='*55}")

        try:
            schedule = f1.get_event_schedule(year, include_testing=False)
        except Exception as e:
            print(f"  Could not fetch schedule for {year}: {e}")
            continue

        for _, event in schedule.iterrows():
            gp_name   = event["EventName"]
            round_num = int(event["RoundNumber"])

            print(f"  [{year} R{round_num:02d}] {gp_name} ...", end=" ", flush=True)
            total_sessions += 1

            try:
                session = f1.get_session(year, round_num, "R")
                # Load only laps + weather — skip telemetry (huge, not needed)
                session.load(laps=True, weather=True, telemetry=False, messages=False)

                frames = process_session(session, year, gp_name)
                all_frames.extend(frames)

                lap_count = sum(len(f) for f in frames)
                print(f"✓  {lap_count} laps from {len(frames)} drivers")

            except Exception as e:
                failed_sessions += 1
                print(f"✗  {e}")

    # ── Assemble final CSV ────────────────────────────────────────────────────
    if not all_frames:
        print("\nNo data collected. Check your FastF1 cache and network connection.")
        return

    final_cols = [
        "Year", "GrandPrix", "Driver",
        "LapNumber", "Stint", "Compound", "TyreLife",
        "SpeedI1", "SpeedI2", "SpeedFL",
        "AirTemp", "Humidity", "TrackTemp",
        "LapTime",
    ]

    full_df = pd.concat(all_frames, ignore_index=True)[final_cols]
    full_df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n{'='*55}")
    print(f"  DONE")
    print(f"  Total sessions attempted : {total_sessions}")
    print(f"  Sessions failed          : {failed_sessions}")
    print(f"  Laps collected           : {len(full_df):,}")
    print(f"  Seasons                  : {sorted(full_df['Year'].unique().tolist())}")
    print(f"  Unique drivers           : {full_df['Driver'].nunique()}")
    print(f"  Unique GPs               : {full_df['GrandPrix'].nunique()}")
    print(f"  Saved to                 : {OUTPUT_CSV}")
    print(f"{'='*55}")


if __name__ == "__main__":
    build_training_data()
