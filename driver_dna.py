"""
driver_dna.py — Computes 6-dimensional Driver DNA metrics for radar chart comparison.

Metrics:
  1. Average top speed (SpeedFL)           — higher is better
  2. Average clean lap time                — lower is better (inverted)
  3. Tyre degradation rate (s / tyre lap)  — lower is better (inverted)
  4. Sector 1 average pace                 — lower is better (inverted)
  5. Sector 2 average pace                 — lower is better (inverted)
  6. Sector 3 average pace                 — lower is better (inverted)

Each metric is normalised to [50, 100] relative to the two drivers being compared:
  - Winner of each metric always scores 100
  - Loser scores 50 (not 0, so the radar chart never fully collapses)
  - Equal performance → both score 75
"""

import os
import numpy as np
import fastf1 as f1

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")

METRIC_LABELS = [
    "Top Speed",
    "Lap Time",
    "Tyre Degradation",
    "Sector 1",
    "Sector 2",
    "Sector 3",
]

# Which metrics are "lower raw value = better"
INVERT = {
    "avg_speed":    False,
    "avg_lap_time": True,
    "deg_rate":     True,
    "sector1":      True,
    "sector2":      True,
    "sector3":      True,
}


class DriverDNA:
    def __init__(self):
        os.makedirs(CACHE_PATH, exist_ok=True)
        f1.Cache.enable_cache(CACHE_PATH)

    # ── Private helpers ────────────────────────────────────────────────────────

    def _load_session(self, year: int, gp):
        """Load a race session with only lap data (no heavy telemetry)."""
        session = f1.get_session(year, gp, "R")
        session.load(laps=True, telemetry=False, weather=False, messages=False)
        return session

    def _compute_metrics(self, laps):
        """Return a dict of 6 raw metrics for a driver's laps, or None if insufficient."""
        try:
            clean = laps.pick_accurate()
        except Exception:
            clean = laps  # fallback if pick_accurate() fails

        # Require at least 5 clean laps
        clean = clean.dropna(subset=["LapTime"])
        if len(clean) < 5:
            return None

        lap_times = clean["LapTime"].dt.total_seconds()

        # Sector times — drop NaN rows per column
        s1 = clean["Sector1Time"].dropna().dt.total_seconds()
        s2 = clean["Sector2Time"].dropna().dt.total_seconds()
        s3 = clean["Sector3Time"].dropna().dt.total_seconds()

        return {
            "avg_speed":    float(clean["SpeedFL"].dropna().mean()),
            "avg_lap_time": float(lap_times.mean()),
            "deg_rate":     self._deg_rate(clean),
            "sector1":      float(s1.mean()) if len(s1) > 0 else None,
            "sector2":      float(s2.mean()) if len(s2) > 0 else None,
            "sector3":      float(s3.mean()) if len(s3) > 0 else None,
        }

    @staticmethod
    def _deg_rate(laps) -> float:
        """
        Estimate tyre degradation as the average slope of (TyreLife → LapTime)
        across all stints with ≥3 laps. Returns seconds-per-lap-of-tyre-life.
        """
        slopes = []
        for _, stint in laps.groupby("Stint"):
            valid = stint.dropna(subset=["TyreLife", "LapTime"])
            if len(valid) < 3:
                continue
            x = valid["TyreLife"].values.astype(float)
            y = valid["LapTime"].dt.total_seconds().values
            try:
                slope = float(np.polyfit(x, y, 1)[0])
                slopes.append(max(0.0, slope))  # clamp: negative slope = unrealistic
            except Exception:
                pass
        return float(np.mean(slopes)) if slopes else 0.05

    @staticmethod
    def _score_pair(v1, v2, invert: bool):
        """
        Normalise two values to [50, 100].
        If invert=True, lower raw value wins (e.g. lap time).
        Returns (score1, score2).
        """
        # Replace None / NaN with the worse of the two
        if v1 is None or (isinstance(v1, float) and np.isnan(v1)):
            v1 = v2 if v2 is not None else 0.0
        if v2 is None or (isinstance(v2, float) and np.isnan(v2)):
            v2 = v1

        a, b = (1 / max(v1, 1e-9), 1 / max(v2, 1e-9)) if invert else (v1, v2)
        lo, hi = min(a, b), max(a, b)

        if hi == lo:
            return 75.0, 75.0

        s1 = 50.0 + (a - lo) / (hi - lo) * 50.0
        s2 = 50.0 + (b - lo) / (hi - lo) * 50.0
        return round(s1, 1), round(s2, 1)

    def _normalise(self, m1: dict, m2: dict):
        """Convert two raw metric dicts to parallel score lists."""
        scores1, scores2 = [], []
        for key, inv in INVERT.items():
            s1, s2 = self._score_pair(m1.get(key), m2.get(key), inv)
            scores1.append(s1)
            scores2.append(s2)
        return scores1, scores2

    @staticmethod
    def _fmt_raw(m: dict) -> dict:
        """Round raw metrics for JSON output."""
        return {
            "avg_speed":    round(m["avg_speed"], 1)    if m.get("avg_speed")    else None,
            "avg_lap_time": round(m["avg_lap_time"], 3) if m.get("avg_lap_time") else None,
            "deg_rate":     round(m["deg_rate"], 4)     if m.get("deg_rate")     else None,
            "sector1":      round(m["sector1"], 3)      if m.get("sector1")      else None,
            "sector2":      round(m["sector2"], 3)      if m.get("sector2")      else None,
            "sector3":      round(m["sector3"], 3)      if m.get("sector3")      else None,
        }

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_race_dna(self, driver1: str, driver2: str, year: int, gp: str):
        """Compute Driver DNA for a single race. Returns (data, error)."""
        d1 = driver1.strip().upper()
        d2 = driver2.strip().upper()
        try:
            session = self._load_session(year, gp)

            d1_laps = session.laps.pick_driver(d1)
            d2_laps = session.laps.pick_driver(d2)

            if d1_laps.empty:
                return None, f"Driver '{d1}' did not race at {gp} {year}."
            if d2_laps.empty:
                return None, f"Driver '{d2}' did not race at {gp} {year}."

            m1 = self._compute_metrics(d1_laps)
            m2 = self._compute_metrics(d2_laps)

            if m1 is None:
                return None, f"Not enough clean laps for {d1} at {gp} {year}."
            if m2 is None:
                return None, f"Not enough clean laps for {d2} at {gp} {year}."

            scores1, scores2 = self._normalise(m1, m2)

            return {
                "mode":    "race",
                "drivers": [d1, d2],
                "gp":      gp,
                "year":    year,
                "labels":  METRIC_LABELS,
                "scores":  [scores1, scores2],
                "raw":     {d1: self._fmt_raw(m1), d2: self._fmt_raw(m2)},
            }, None

        except Exception as e:
            return None, str(e)

    def get_season_dna(self, driver1: str, driver2: str, year: int):
        """
        Average Driver DNA across all rounds both drivers started in a season.
        Returns (data, error). Will take several minutes on a cold cache.
        """
        d1 = driver1.strip().upper()
        d2 = driver2.strip().upper()
        try:
            schedule = f1.get_event_schedule(year, include_testing=False)

            all_m1, all_m2, rounds_used = [], [], []

            for _, event in schedule.iterrows():
                gp_name   = event["EventName"]
                round_num = int(event["RoundNumber"])
                try:
                    session = f1.get_session(year, round_num, "R")
                    session.load(laps=True, telemetry=False, weather=False, messages=False)

                    d1_laps = session.laps.pick_driver(d1)
                    d2_laps = session.laps.pick_driver(d2)

                    if d1_laps.empty or d2_laps.empty:
                        continue

                    m1 = self._compute_metrics(d1_laps)
                    m2 = self._compute_metrics(d2_laps)

                    if m1 and m2:
                        all_m1.append(m1)
                        all_m2.append(m2)
                        rounds_used.append(gp_name)

                except Exception:
                    continue  # skip rounds that fail (testing, cancelled, etc.)

            if not all_m1:
                return None, (
                    f"No shared races found for {d1} and {d2} in {year}. "
                    "Check driver codes and year."
                )

            def _avg(mlist):
                return {
                    key: float(np.nanmean([m[key] for m in mlist if m.get(key) is not None]))
                    for key in INVERT
                }

            avg_m1 = _avg(all_m1)
            avg_m2 = _avg(all_m2)
            scores1, scores2 = self._normalise(avg_m1, avg_m2)

            return {
                "mode":        "season",
                "drivers":     [d1, d2],
                "year":        year,
                "rounds":      len(all_m1),
                "rounds_list": rounds_used,
                "labels":      METRIC_LABELS,
                "scores":      [scores1, scores2],
                "raw":         {d1: self._fmt_raw(avg_m1), d2: self._fmt_raw(avg_m2)},
            }, None

        except Exception as e:
            return None, str(e)
