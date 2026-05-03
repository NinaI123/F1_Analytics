import os 
import fastf1 as f1
import plotly.express as px
import pandas as pd
from flask import request
import plotly.graph_objects as go

class RPM():
    def __init__(self):
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def get_data(self, year, gp, session_type, driver, lap_number):
        try:
            year       = int(year)
            lap_number = int(lap_number)
            session = f1.get_session(year, gp, session_type)
            session.load()
            driver_laps = session.laps.pick_driver(driver)
            lap = driver_laps.loc[driver_laps['LapNumber'] == lap_number]
            if lap.empty:
                return None, f'Lap {lap_number} not found for driver {driver} in {gp} {year}'
            telemetry = lap.get_telemetry()
            return {
                'x': telemetry['Time'].dt.total_seconds().fillna(0).tolist(),
                'y': telemetry['RPM'].fillna(0).tolist(),
                'title': f'{driver} RPM — {gp} {year} — Lap {lap_number}',
                'label': 'RPM', 'yaxis': 'RPM', 'mode': 'lines',
            }, None
        except Exception as e:
            return None, str(e)

        