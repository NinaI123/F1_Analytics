from flask import Flask, render_template, request, jsonify
from speed_time import SpeedTime
from throttle import Throttles
from brake import Brake
from rpm import RPM
from drs import DRS
from gear import Gear
from all_laps import AllLaps
from ai_model import LapPredict
from identifier import Identify
from identifier_train import rf_classifier, team_labels, preprocess_image, vgg_model
import os
import joblib
from flask_cors import CORS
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


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# ── Telemetry API endpoints ───────────────────────────────────────────────────
# Each accepts: ?year=&gp=&session_type=&driver=&lap_number=
# Returns JSON: {x, y, title, label, yaxis, mode} or {error}

def _telemetry_params():
    """Extract and return common query params from the request."""
    return (
        request.args.get("year"),
        request.args.get("gp"),
        request.args.get("session_type"),
        request.args.get("driver"),
        request.args.get("lap_number"),
    )

@app.route("/api/telemetry/laps")
def api_laps():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = all_laps.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

@app.route("/api/telemetry/speed")
def api_speed():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = speed_time.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

@app.route("/api/telemetry/throttle")
def api_throttle():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = throttle.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

@app.route("/api/telemetry/brake")
def api_brake():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = brake.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

@app.route("/api/telemetry/rpm")
def api_rpm():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = rpm.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

@app.route("/api/telemetry/drs")
def api_drs():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = drs.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

@app.route("/api/telemetry/gear")
def api_gear():
    year, gp, session_type, driver, lap_number = _telemetry_params()
    data, error = gear.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return jsonify({"error": error}), 400
    return jsonify(data)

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


# rf_classifier and team_labels are already loaded via the identifier_train import above.
# Alias them for use in the /identify route.
app.config["UPLOAD_FOLDER_F1"] = "uploads"
model       = rf_classifier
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
