import os
import fastf1 as f1
from fastf1 import plotting
import plotly.express as px
import pandas as pd
from flask import request
import plotly.graph_objects as go

class SpeedTime:
    def __init__(self):
        cache_path = os.path.join(os.getcwd(), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def plot_driver_lap(self, year, gp, session_type, driver, lap_number):
        try:
            year = int(year)
            lap_number = int(lap_number)

            session = f1.get_session(year, gp, session_type)
            session.load()

            driver_laps = session.laps.pick_driver(driver)
            lap = driver_laps.loc[driver_laps['LapNumber'] == lap_number]
            
            if lap.empty:
                return None, f"Lap {lap_number} not found for driver {driver} in {gp} {year}"

            telemetry = lap.get_telemetry()
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=telemetry['Time'],
                y=telemetry['Speed'],
                mode='lines',
                name='Speed'
            ))

            fig.update_layout(
                title=f'{driver} Speed - {gp} {year} - Lap {lap_number}',
                xaxis_title="Time",
                yaxis_title="Speed",
                template="plotly_dark"
            )
            # df = pd.DataFrame({'Time': telemetry['Time'], 'Speed': telemetry['Speed']})

            # fig = px.line(df, x='Time', y='Speed', title=f'{driver} Speed - {gp} {year} - Lap {lap_number}')
            graph_html = fig.to_html(full_html=False)

            return graph_html, None  #Always return exactly two values
        except Exception as e:
            return None, str(e)  #Always return exactly two values
