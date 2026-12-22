"""Load the trained pipeline and turn a validated payload into a price estimate."""
import json
from pathlib import Path

import joblib
import pandas as pd

from config import CITIES, CITY_PROFILE, FEATURES, FURNISHING
from src.validation import validate_payload

ROUND_TO = 10_000


def _round(value: float) -> int:
    return int(round(value / ROUND_TO) * ROUND_TO)


class Predictor:
    def __init__(self, model_path, metrics_path):
        model_path, metrics_path = Path(model_path), Path(metrics_path)
        if not model_path.exists() or not metrics_path.exists():
            raise FileNotFoundError("Model not found. Run `python -m src.train` first.")
        self.model = joblib.load(model_path)
        self.metrics = json.loads(metrics_path.read_text())

    def summary(self) -> dict:
        m = self.metrics
        return {
            "name": m["model_name"], "trained_at": m["trained_at"], "rows": m["n_rows"],
            "median_error_pct": round(m["test_metrics"]["median_ape"], 1),
            "r2": round(m["test_metrics"]["r2"], 3), "interval_level": m["interval"]["level"],
            "data_source": m["data_source"], "sklearn_version": m["sklearn_version"],
        }

    def _warnings(self, clean: dict) -> list:
        ranges, notes = self.metrics["feature_ranges"], []
        lo, hi = ranges["area_sqft"]
        if not lo <= clean["area_sqft"] <= hi:
            notes.append(f"The area is outside the {lo:,.0f}-{hi:,.0f} sq ft range the model was trained on, "
                         "so this estimate is less reliable.")
        age = clean.get("age_years")
        if age == age and not ranges["age_years"][0] <= age <= ranges["age_years"][1]:
            notes.append("The property's age is outside the range the model was trained on.")
        per_bhk = clean["area_sqft"] / max(clean["bhk"], 1)
        lo, hi = ranges["area_per_bhk"]
        if not lo <= per_bhk <= hi:
            notes.append(f"{per_bhk:,.0f} sq ft per BHK is unusual (typical: {lo:,.0f}-{hi:,.0f}). "
                         "Check the area and BHK.")
        return notes

    def _predict_rows(self, rows: list) -> list:
        frame = pd.DataFrame(rows)[FEATURES]
        return [float(v) for v in self.model.predict(frame)]

    def _what_if(self, clean: dict, base: float) -> list:
        variants = []
        for option in FURNISHING:
            if option != clean["furnishing"]:
                variants.append((f"{option} instead of {clean['furnishing'].lower()}", {"furnishing": option}))
        # Only suggest changes that make sense: no lifts in houses, no metro in cities without one.
        options = [("gated_society", "gated society")]
        if clean["property_type"] in ("Apartment", "Builder Floor"):
            options.append(("has_lift", "lift"))
        if CITY_PROFILE[clean["city"]]["metro"]:
            options.append(("near_metro", "metro station nearby"))
        for key, text in options:
            variants.append((("Without " if clean[key] else "With ") + text, {key: 1 - clean[key]}))
        parking = clean["parking"]
        if parking == parking and parking < 3:
            variants.append(("One more parking spot", {"parking": parking + 1}))
        prices = self._predict_rows([{**clean, **change} for _, change in variants])
        items = [{"label": label, "delta": _round(p - base), "percent": round((p - base) / base * 100, 1)}
                 for (label, _), p in zip(variants, prices)]
        items = [i for i in items if abs(i["percent"]) >= 0.5]
        return sorted(items, key=lambda i: abs(i["delta"]), reverse=True)[:4]

    def predict(self, payload: dict) -> dict:
        clean = validate_payload(payload)
        cities = [{**clean, "city": c} for c in CITIES]
        base, *others = self._predict_rows([clean] + cities)
        interval = self.metrics["interval"]
        comparison = sorted(
            ({"city": c, "price": _round(p), "selected": c == clean["city"]} for c, p in zip(CITIES, others)),
            key=lambda i: i["price"], reverse=True)
        return {
            "price": _round(base),
            "low": _round(base * interval["lower_ratio"]),
            "high": _round(base * interval["upper_ratio"]),
            "price_per_sqft": int(round(base / clean["area_sqft"], -1)),
            "interval_level": interval["level"],
            "what_if": self._what_if(clean, base),
            "city_comparison": comparison,
            "warnings": self._warnings(clean),
            "model": self.summary(),
        }
