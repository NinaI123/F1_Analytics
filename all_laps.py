import os
import fastf1 as f1
from fastf1 import plotting
import plotly.express as px
import pandas as pd
from flask import request
import plotly.graph_objects as go

class AllLaps:
    def __init__(self):
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def get_data(self, year, gp, session_type, driver, lap_number=None):
        """Return all-laps chart data. lap_number is accepted but unused."""
        try:
            year = int(year)
            session = f1.get_session(year, gp, session_type)
            session.load()

            driver_laps = session.laps.pick_driver(driver)
            driver_laps = driver_laps[driver_laps['LapNumber'] > 2]

            x = driver_laps['LapNumber'].tolist()
            y = driver_laps['LapTime'].dt.total_seconds().fillna(0).tolist()

            return {
                'x':     x,
                'y':     y,
                'title': f'Lap Times — {driver} — {gp} {year}',
                'label': 'Lap Time',
                'yaxis': 'Lap Time (s)',
                'mode':  'lines+markers',
            }, None
        except Exception as e:
            return None, str(e)

