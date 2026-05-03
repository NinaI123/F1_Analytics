from flask import Flask, render_template, request
from speed_time import SpeedTime  # Import the class
from throttle import Throttles
from brake import Brake
from rpm import RPM
from drs import DRS
from gear import Gear
from all_laps import AllLaps
from ai_model import LapPredict
from identifier import Identify
from identifier_train import rf_classifier , team_labels , preprocess_image  , vgg_model
import os

from flask_cors import CORS
#to save files
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)

speed_time = SpeedTime() # Create instances 
throttle = Throttles()
brake = Brake()
rpm = RPM()
gear = Gear()
drs = DRS()
all_laps= AllLaps()
lap_predictor = LapPredict()
identifier = Identify()


@app.route("/", methods=["GET", "POST"])
def home():
    graph0_html = None
    graph_html = None
    graph2_html = None
    graph3_html  = None
    graph4_html  = None
    graph5_html  = None
    graph6_html  = None
    error_message0 = None
    error_message = None
    error_message2 = None
    error_message3 = None
    error_message4 = None
    error_message5 = None
    error_message6 = None

    if request.method == "POST":
        year = request.form.get("year")
        gp = request.form.get("gp")
        session_type = request.form.get("session_type")
        driver = request.form.get("driver")
        lap_number = request.form.get("lap_number")

        try:
            graph0_html, error_message0 = all_laps.plot_all_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message0 = f"Error in All laps graph: {str(e)}"

        try:
            graph_html, error_message = speed_time.plot_driver_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message = f"Error in speed graph: {str(e)}"

        try:
            graph2_html, error_message2 = throttle.plot_throttle_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message2 = f"Error in throttle graph: {str(e)}"
        try:
            graph3_html, error_message3 = brake.plot_brake_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message3 = f"Error in Brake graph: {str(e)}"

        try:
            graph4_html, error_message4 = rpm.plot_rpm_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message4 = f"Error in RPM graph: {str(e)}"
        
        try:
            graph5_html, error_message5 = drs.plot_drs_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message5 = f"Error in DRS graph: {str(e)}"
        
        try:
            graph6_html, error_message6 = gear.plot_gear_lap(year, gp, session_type, driver, lap_number)
        except Exception as e:
            error_message6 = f"Error in Gear graph: {str(e)}"

    return render_template("index.html",graph0_html=graph0_html, graph_html=graph_html, graph2_html=graph2_html , graph3_html=graph3_html , graph4_html=graph4_html , graph5_html=graph5_html, graph6_html=graph6_html, error_message0 = error_message0 , error_message=error_message , error_message2=error_message2 ,error_message3=error_message3 , error_message4 =error_message4 , error_message5=error_message5 , error_message6 =error_message6)

@app.route("/lapPrediction", methods=["GET", "POST"])
def lap_prediction():
    result = None
    if request.method == "POST":
        result = lap_predictor.lap_predict_model(
            request.form.get("year"),
            request.form.get("gp"),
            request.form.get("session_type"),
            request.form.get("driver"),
            request.form.get("lapNumber"),
            request.form.get("stint"),
            request.form.get("compound"),
            request.form.get("airtemp"),
            request.form.get("humidity"),
            request.form.get("tracktemp"),
            request.form.get("tyrelife"),
            request.form.get("speedI1"),
            request.form.get("speedI2"),
            request.form.get("speedFL")
        )
        print("Result:", result) 
    return render_template("lap_predict.html", result=result)

@app.route("/racewinners")
def race():
    # Check if plot exists
    plot_path = "static/f1_wins_plot.png"
    if not os.path.exists(plot_path):
        return "Run visualize.py first to generate the plot!"
    
    return render_template("racewin.html")


import joblib
app.config["UPLOAD_FOLDER_F1"] = "uploads"  # Folder to save uploaded images
# Load the saved model
rf_classifier = joblib.load("f1_rf_model.pkl")

# Load the saved team labels
team_labels = joblib.load("f1_team_labels.pkl")
model = rf_classifier
labels_dict = team_labels
@app.route("/identify" , methods=["GET", "POST"])
def identify():
    if request.method == "POST":
        try:
            file = request.files.get("f1car")
            if not file:
                return render_template("identify.html" , result1 = "No file selected")
            
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config["UPLOAD_FOLDER_F1"] , filename)
            os.makedirs(app.config["UPLOAD_FOLDER_F1"], exist_ok=True)  # Ensure directory exists

            file.save(file_path)
            result1 = identifier.predict_f1_car(file_path , model , labels_dict)

            return render_template("identify.html" ,result1 = result1)
        except Exception as e:
            return render_template("identify.html", result1=f"Error: {e}")
    return render_template("identify.html")


if __name__ == "__main__":
    app.run( port = 5500 , debug=True)
