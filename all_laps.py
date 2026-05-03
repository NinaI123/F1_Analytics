import os
import fastf1 as f1
from fastf1 import plotting
import plotly.express as px
import pandas as pd
from flask import request
import plotly.graph_objects as go

class AllLaps:
    def __init__(self):
        cache_path = os.path.join(os.getcwd(), "cache")
        os.makedirs(cache_path, exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def plot_all_lap(self, year, gp, session_type, driver, lap_number):
        try:
            year = int(year)
            lap_number = int(lap_number)
             # Load session
            session = f1.get_session(year, gp, session_type)
            session.load()
            
            # Get laps for the selected driver
            driver_laps = session.laps.pick_driver(driver)
            driver_laps = driver_laps[driver_laps['LapNumber'] > 2]

            # Extract lap numbers and their corresponding lap times
            lap_numbers = driver_laps['LapNumber']
            lap_times = driver_laps['LapTime'].dt.total_seconds()  # Convert to seconds for plotting

            # Create a DataFrame for Plotly
            lap_data = pd.DataFrame({
                "Lap Number": lap_numbers,
                "Lap Time (seconds)": lap_times
            })

            # Create a scatter plot with lines connecting the points
            fig0 = px.line(lap_data, x="Lap Number", y="Lap Time (seconds)", 
                        markers=True,  # This ensures dots are visible
                        title=f"Lap Times for {driver} in {gp} {year}",
                        labels={"Lap Number": "Lap Number", "Lap Time (seconds)": "Lap Time (s)"})
            fig0.update_layout(

                template="plotly_dark"
            )
     
            graph0_html = fig0.to_html(full_html=False)

            return graph0_html, None  #Always return exactly two values
        except Exception as e:
            return None, str(e)  #Always return exactly two values
