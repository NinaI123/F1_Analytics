"""
ai_model.py — Inference only. No training, no data fetching.

Loads the 5 pkl files saved by train_model.py once at startup,
then predicts lap times instantly from user inputs.

Run order (one time, offline):
    python data_builder.py     # builds f1_training_data.csv
    python train_model.py      # builds lap_model.pkl + encoder pkls

Then just start the Flask app normally.
"""

import pandas as pd
import joblib
import os

REQUIRED_FILES = [
    "lap_model.pkl",
    "compound_encoder.pkl",
    "driver_encoder.pkl",
    "gp_encoder.pkl",
    "lap_feature_cols.pkl",
]

# Short-name → full trained name for Grand Prix.
# Keys are UPPERCASED so matching is always case-insensitive.
GP_ALIASES = {
    "MONACO":          "Monaco Grand Prix",
    "CHINA":           "Chinese Grand Prix",
    "CHINESE":         "Chinese Grand Prix",
    "BAHRAIN":         "Bahrain Grand Prix",
    "AUSTRALIA":       "Australian Grand Prix",
    "AUSTRIAN":        "Austrian Grand Prix",
    "AUSTRIA":         "Austrian Grand Prix",
    "SPAIN":           "Spanish Grand Prix",
    "SPANISH":         "Spanish Grand Prix",
    "BRITAIN":         "British Grand Prix",
    "BRITISH":         "British Grand Prix",
    "UK":              "British Grand Prix",
    "HUNGARY":         "Hungarian Grand Prix",
    "HUNGARIAN":       "Hungarian Grand Prix",
    "ITALY":           "Italian Grand Prix",
    "ITALIAN":         "Italian Grand Prix",
    "RUSSIA":          "Russian Grand Prix",
    "RUSSIAN":         "Russian Grand Prix",
    "TURKEY":          "Turkish Grand Prix",
    "TURKISH":         "Turkish Grand Prix",
    "USA":             "United States Grand Prix",
    "US":              "United States Grand Prix",
    "UNITED STATES":   "United States Grand Prix",
    "MEXICO":          "Mexico City Grand Prix",
    "MEXICAN":         "Mexico City Grand Prix",
    "BRAZIL":          "São Paulo Grand Prix",
    "BRAZILIAN":       "São Paulo Grand Prix",
    "SAO PAULO":       "São Paulo Grand Prix",
    "ABU DHABI":       "Abu Dhabi Grand Prix",
    "QATAR":           "Qatar Grand Prix",
    "SAUDI":           "Saudi Arabian Grand Prix",
    "SAUDI ARABIA":    "Saudi Arabian Grand Prix",
    "SINGAPORE":       "Singapore Grand Prix",
    "JAPAN":           "Japanese Grand Prix",
    "JAPANESE":        "Japanese Grand Prix",
    "CANADA":          "Canadian Grand Prix",
    "CANADIAN":        "Canadian Grand Prix",
    "DUTCH":           "Dutch Grand Prix",
    "NETHERLANDS":     "Dutch Grand Prix",
    "MIAMI":           "Miami Grand Prix",
    "LAS VEGAS":       "Las Vegas Grand Prix",
    "IMOLA":           "Emilia Romagna Grand Prix",
    "EMILIA ROMAGNA":  "Emilia Romagna Grand Prix",
    "STYRIA":          "Styrian Grand Prix",
    "STYRIAN":         "Styrian Grand Prix",
    "EIFEL":           "Eifel Grand Prix",
    "TUSCANY":         "Tuscan Grand Prix",
    "TUSCAN":          "Tuscan Grand Prix",
    "SAKHIR":          "Sakhir Grand Prix",
    "AZERBAIJAN":      "Azerbaijan Grand Prix",
    "BAKU":            "Azerbaijan Grand Prix",
    "PORTUGAL":        "Portuguese Grand Prix",
    "PORTUGUESE":      "Portuguese Grand Prix",
}


class LapPredict:
    def __init__(self):
        # Check all model files exist before the server even starts serving
        missing = [f for f in REQUIRED_FILES if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(
                f"Missing model files: {missing}\n"
                "Run data_builder.py then train_model.py first."
            )

        self.model        = joblib.load("lap_model.pkl")
        self.compound_enc = joblib.load("compound_encoder.pkl")
        self.driver_enc   = joblib.load("driver_encoder.pkl")
        self.gp_enc       = joblib.load("gp_encoder.pkl")
        self.feature_cols = joblib.load("lap_feature_cols.pkl")

        print("[LapPredict] Models loaded. Ready to predict.")

    # ── Private helper ────────────────────────────────────────────────────────
    def _encode(self, encoder, raw_value: str, label_name: str) -> int:
        """
        Encode a single string value using a fitted LabelEncoder.

        Resolution order:
          1. For GP: apply the GP_ALIASES short-name map (case-insensitive key).
          2. Try an exact match against encoder.classes_.
          3. Fall back to a case-insensitive match (title-case GP names stored in
             the encoder are found even if the user typed 'MONACO GRAND PRIX').
          4. Raise ValueError with the full known-values list if still no match.
        """
        value = raw_value.strip() if isinstance(raw_value, str) else str(raw_value)

        # Step 1 — alias map for GP shortnames
        if label_name == "GrandPrix":
            value = GP_ALIASES.get(value.upper(), value)

        # Step 2 — exact match
        if value not in encoder.classes_:
            # Step 3 — case-insensitive fallback
            upper_map = {c.upper(): c for c in encoder.classes_}
            value = upper_map.get(value.upper(), value)

        # Step 4 — error with known list
        if value not in encoder.classes_:
            known = sorted(encoder.classes_.tolist())
            raise ValueError(
                f"Unknown {label_name}: '{raw_value}'. "
                f"Known values: {known}"
            )
        return int(encoder.transform([value])[0])

    # ── Public prediction method (interface unchanged from old ai_model.py) ───
    def lap_predict_model(
        self,
        year, gp, session_type, driver,       # session_type not used as feature
        lapNumber, stint, compound,
        airtemp, humidity, tracktemp, tyrelife,
        speedI1, speedI2, speedFL,
    ):
        """
        Predict a lap time in seconds. Returns a float on success,
        or a descriptive error string if encoding fails.
        session_type is accepted for interface compatibility but ignored —
        the model was trained on Race session data.
        """
        try:
            compound_code = self._encode(self.compound_enc, compound,  "Compound")
            driver_code   = self._encode(self.driver_enc,   driver,    "Driver")
            gp_code       = self._encode(self.gp_enc,       gp,        "GrandPrix")
        except ValueError as e:
            return f"Input error: {e}"

        row = pd.DataFrame([{
            "Year":      int(year),
            "GrandPrix": gp_code,
            "Driver":    driver_code,
            "LapNumber": int(lapNumber),
            "Stint":     int(stint),
            "Compound":  compound_code,
            "TyreLife":  int(tyrelife),
            "SpeedI1":   float(speedI1),
            "SpeedI2":   float(speedI2),
            "SpeedFL":   float(speedFL),
            "AirTemp":   float(airtemp),
            "Humidity":  float(humidity),
            "TrackTemp": float(tracktemp),
        }])[self.feature_cols]   # enforce column order seen during training

        predicted = self.model.predict(row)
        return round(float(predicted[0]), 3)