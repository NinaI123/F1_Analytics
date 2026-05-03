"""
main.py — Single FastAPI application.
Replaces both app.py (Flask) and the old FastAPI stub that only had /predict_top3.

Run with:
    uvicorn main:app --reload --port 8000

All routes from app.py are migrated here. The old app.py is kept as
app_flask_legacy.py for reference but is no longer used.
"""

import os
import shutil
import pandas as pd
import joblib

from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from werkzeug.utils import secure_filename

from speed_time import SpeedTime
from throttle import Throttles
from brake import Brake
from rpm import RPM
from drs import DRS
from gear import Gear
from all_laps import AllLaps
from ai_model import LapPredict
from identifier import Identify
from identifier_train import rf_classifier, team_labels
from driver_dna import DriverDNA

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="F1 Analytics", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ── Service instances (created once at startup) ────────────────────────────────
speed_time    = SpeedTime()
throttle      = Throttles()
brake         = Brake()
rpm           = RPM()
gear          = Gear()
drs           = DRS()
all_laps      = AllLaps()
lap_predictor = LapPredict()
identifier    = Identify()
dna           = DriverDNA()

# ── RF car identifier globals ──────────────────────────────────────────────────
UPLOAD_FOLDER = "uploads"
model         = rf_classifier   # already loaded by identifier_train import
labels_dict   = team_labels

# ── Top-3 predictor (preserved from old main.py) ──────────────────────────────
top3_model = joblib.load("top3_f1_predictor.joblib")


# ── HTML page routes ───────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/lapPrediction", response_class=HTMLResponse)
async def lap_prediction_get(request: Request):
    return templates.TemplateResponse(
        "lap_predict.html", {
            "request":          request,
            "result":           None,
            "known_gps":        sorted(lap_predictor.gp_enc.classes_.tolist()),
            "known_drivers":    sorted(lap_predictor.driver_enc.classes_.tolist()),
            "known_compounds":  sorted(lap_predictor.compound_enc.classes_.tolist()),
        }
    )


@app.post("/lapPrediction", response_class=HTMLResponse)
async def lap_prediction_post(
    request:      Request,
    year:         str = Form(...),
    gp:           str = Form(...),
    session_type: str = Form(...),
    driver:       str = Form(...),
    lapNumber:    str = Form(...),
    stint:        str = Form(...),
    compound:     str = Form(...),
    airtemp:      str = Form(...),
    humidity:     str = Form(...),
    tracktemp:    str = Form(...),
    tyrelife:     str = Form(...),
    speedI1:      str = Form(...),
    speedI2:      str = Form(...),
    speedFL:      str = Form(...),
):
    result = lap_predictor.lap_predict_model(
        year, gp, session_type, driver,
        lapNumber, stint, compound,
        airtemp, humidity, tracktemp, tyrelife,
        speedI1, speedI2, speedFL,
    )
    print("Lap prediction result:", result)
    return templates.TemplateResponse(
        "lap_predict.html", {
            "request":          request,
            "result":           result,
            "known_gps":        sorted(lap_predictor.gp_enc.classes_.tolist()),
            "known_drivers":    sorted(lap_predictor.driver_enc.classes_.tolist()),
            "known_compounds":  sorted(lap_predictor.compound_enc.classes_.tolist()),
        }
    )


@app.get("/racewinners", response_class=HTMLResponse)
async def race(request: Request):
    if not os.path.exists("static/f1_wins_plot.png"):
        return HTMLResponse("Run visualize.py first to generate the plot!")
    return templates.TemplateResponse("racewin.html", {"request": request})


@app.get("/identify", response_class=HTMLResponse)
async def identify_get(request: Request):
    return templates.TemplateResponse(
        "identify.html", {"request": request, "result1": None}
    )


@app.post("/identify", response_class=HTMLResponse)
async def identify_post(request: Request, f1car: UploadFile = File(...)):
    try:
        if not f1car.filename:
            return templates.TemplateResponse(
                "identify.html", {"request": request, "result1": "No file selected"}
            )
        filename  = secure_filename(f1car.filename)
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)

        # Write the uploaded bytes to disk (sync — file is small)
        with open(file_path, "wb") as buf:
            shutil.copyfileobj(f1car.file, buf)

        result1 = identifier.predict_f1_car(file_path, model, labels_dict)
        return templates.TemplateResponse(
            "identify.html", {"request": request, "result1": result1}
        )
    except Exception as e:
        return templates.TemplateResponse(
            "identify.html", {"request": request, "result1": f"Error: {e}"}
        )


# ── Telemetry JSON API ─────────────────────────────────────────────────────────
# Returns {x, y, title, label, yaxis, mode} or {error: "..."}
# The {error} format matches what the Plotly.js frontend in index.html expects.

@app.get("/api/telemetry/laps")
async def api_laps(
    year: str, gp: str, session_type: str, driver: str, lap_number: str = None
):
    data, error = all_laps.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/telemetry/speed")
async def api_speed(year: str, gp: str, session_type: str, driver: str, lap_number: str):
    data, error = speed_time.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/telemetry/throttle")
async def api_throttle(year: str, gp: str, session_type: str, driver: str, lap_number: str):
    data, error = throttle.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/telemetry/brake")
async def api_brake(year: str, gp: str, session_type: str, driver: str, lap_number: str):
    data, error = brake.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/telemetry/rpm")
async def api_rpm(year: str, gp: str, session_type: str, driver: str, lap_number: str):
    data, error = rpm.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/telemetry/drs")
async def api_drs(year: str, gp: str, session_type: str, driver: str, lap_number: str):
    data, error = drs.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/telemetry/gear")
async def api_gear(year: str, gp: str, session_type: str, driver: str, lap_number: str):
    data, error = gear.get_data(year, gp, session_type, driver, lap_number)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


# ── Driver DNA ─────────────────────────────────────────────────────────────────

@app.get("/driverDNA", response_class=HTMLResponse)
async def driver_dna_page(request: Request):
    return templates.TemplateResponse("driver_dna.html", {
        "request":       request,
        "known_drivers": sorted(lap_predictor.driver_enc.classes_.tolist()),
        "known_gps":     sorted(lap_predictor.gp_enc.classes_.tolist()),
        "known_years":   list(range(2020, 2026)),
    })


@app.get("/api/driver-dna")
async def api_driver_dna(driver1: str, driver2: str, year: int, gp: str):
    data, error = dna.get_race_dna(driver1, driver2, year, gp)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data


@app.get("/api/driver-dna/season")
async def api_driver_dna_season(driver1: str, driver2: str, year: int):
    data, error = dna.get_season_dna(driver1, driver2, year)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    return data



@app.get("/predict_top3")
async def predict_top3(start_position: int):
    new_data = pd.DataFrame([[start_position]], columns=["Start Position"])
    proba    = top3_model.predict_proba(new_data)[0][1]
    return {
        "Start Position":           start_position,
        "Top 3 Finish Probability": f"{proba * 100:.2f}%",
    }


# ── Dev entrypoint ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
