import os 
import fastf1 as f1
import plotly.express as px
import pandas as pd
from flask import request
import plotly.graph_objects as go

class RPM():
    def __init__(self):
        cache_path = os.path.join(os.getcwd() , "cache")
        os.makedirs(cache_path , exist_ok=True)
        f1.Cache.enable_cache(cache_path)

    def plot_rpm_lap(self , year , gp , session_type , driver , lap_number):
        try:
            year = int(year)
            lap_number = int(lap_number)
            session = f1.get_session(year , gp , session_type)
            session.load()

            driver_laps = session.laps.pick_driver(driver)
            #loc checks for the data of lap of the chosen lap for the question driver
            lap = driver_laps.loc[driver_laps['LapNumber'] == lap_number]
            
            if lap.empty:
                return None, f'Lap {lap_number} not found for driver {driver} in {gp} {year}'
            
            telemetry = lap.get_telemetry()
            fig4 = go.Figure()

            fig4.add_trace(go.Scatter( 
                x = telemetry['Time'] , 
                y = telemetry['RPM'],
                mode = 'lines',
                name = 'RPM'
            ))
            fig4.update_layout(
                xaxis_title = 'Time', 
                yaxis_title = 'RPM',
                template = "plotly_dark"
            )

            graph4_html = fig4.to_html(full_html = False)

            return graph4_html , None
        except Exception as e:
            return None , str(e)
        