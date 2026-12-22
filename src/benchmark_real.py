"""Benchmark the modelling approach on a public Indian listings dataset.

    python -m src.benchmark_real

The public data has fewer columns than the app's schema (no property type, furnishing,
amenities, or locality tier), so this is a separate, smaller model. It answers one
question: how well does this approach work on data we did not generate ourselves?
Results go to reports/real_data_benchmark.json.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_DIR, RANDOM_STATE, REPORT_DIR
from src.formatting import format_inr

log = logging.getLogger(__name__)
CSV = DATA_DIR / "real" / "india_housing_public.csv"
NUMERIC = ["area_sqft", "bhk", "bathrooms", "floor", "age_years"]
MIN_PPSF, MAX_PPSF = 1_000, 150_000  # drop rows whose price per sq ft is clearly a data error


def load(path=CSV) -> tuple[pd.DataFrame, int]:
    df = pd.read_csv(path)
    ppsf = df["price"] / df["area_sqft"]
    keep = ppsf.between(MIN_PPSF, MAX_PPSF)
    return df[keep].reset_index(drop=True), int((~keep).sum())


def model(estimator):
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["city"]),
    ])
    return TransformedTargetRegressor(Pipeline([("prep", pre), ("model", estimator)]),
                                      func=np.log1p, inverse_func=np.expm1)


def scores(y, pred) -> dict:
    ape = np.abs(pred - y) / y * 100
    return {"mae": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred)),
            "median_ape": float(np.median(ape))}


def run(path=CSV, out_dir=REPORT_DIR) -> dict:
    df, dropped = load(path)
    X, y = df[["city"] + NUMERIC], df["price"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    results = {}
    # Simple, strong baseline: city median price per sq ft x area.
    city_ppsf = (y_tr / X_tr["area_sqft"]).groupby(X_tr["city"]).median()
    results["City median price/sq ft x area"] = scores(
        y_te.to_numpy(), (X_te["city"].map(city_ppsf).fillna(city_ppsf.median()) * X_te["area_sqft"]).to_numpy())
    results["Median price"] = scores(
        y_te.to_numpy(), model(DummyRegressor(strategy="median")).fit(X_tr, y_tr).predict(X_te))
    results["Ridge regression"] = scores(y_te.to_numpy(), model(Ridge(alpha=1.0)).fit(X_tr, y_tr).predict(X_te))
    results["Gradient boosting"] = scores(
        y_te.to_numpy(), model(HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                             random_state=RANDOM_STATE)).fit(X_tr, y_tr).predict(X_te))
    summary = {"rows_used": int(len(df)), "rows_dropped_implausible": dropped, "n_test": int(len(X_te)),
               "features": ["city"] + NUMERIC, "results": results}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "real_data_benchmark.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = run()
    log.info("Rows used: %d (dropped %d implausible). Test rows: %d",
             summary["rows_used"], summary["rows_dropped_implausible"], summary["n_test"])
    for name, s in summary["results"].items():
        log.info("%-32s MAE %-12s R2 %6.3f  median error %5.1f%%", name, format_inr(s["mae"]), s["r2"], s["median_ape"])


if __name__ == "__main__":
    main()
