import os
import fastf1 as f1
from fastf1 import plotting
import plotly.express as px
import pandas as pd
from flask import request
import plotly.graph_objects as go

class Brake:
    def __init__(self):
        cache_path = os.path.join(os.getcwd(), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def plot_brake_lap(self, year, gp, session_type, driver, lap_number):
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
              # Create the throttle plot
            fig3 = go.Figure()

            fig3.add_trace(go.Scatter(
                x=telemetry['Time'],
                y=telemetry['Brake'],
                mode='lines',
                name='Brake'
            ))

            fig3.update_layout(
                xaxis_title="Time",
                yaxis_title="Brake",
                template="plotly_dark"
            )

            # df = pd.DataFrame({'Time': telemetry['Time'], 'Throttle': telemetry['Throttle']})

            # fig = px.line(df, x='Time', y='Throttle', title=f'{driver} Throttle - {gp} {year} - Lap {lap_number}')
            graph3_html = fig3.to_html(full_html=False)

            return graph3_html, None  #Always return exactly two values
        except Exception as e:
            return None, str(e)  #Always return exactly two values
