"""Train, tune, evaluate and save the house price model.

Usage:
    python -m src.train                  # uses data/india_houses.csv (generated if missing)
    python -m src.train --data my.csv    # your own data, same columns
    python -m src.train --quick          # smaller models, no tuning (fast check)
"""
import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, cross_validate, train_test_split

from config import CITIES, DATA_PATH, FEATURES, METRICS_PATH, MODEL_DIR, MODEL_PATH, RANDOM_STATE, REPORT_DIR, TARGET
from src.features import add_features
from src.formatting import format_inr
from src.generate_data import generate
from src.pipeline import SEARCH_PREFIX, SEARCH_SPACE, build_model, candidate_models, gradient_boosting

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

log = logging.getLogger(__name__)
INK, ACCENT, MARK = "#161B33", "#2B3A8C", "#F2A900"


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Training data is missing columns: {missing}")
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET] > 0]
    return df.reset_index(drop=True)


def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / y_true * 100
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(ape.mean()),
        "median_ape": float(np.median(ape)),
    }


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _plots(y_test, pred, importance, by_city, report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    lakh = 1e5
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test / lakh, pred / lakh, s=6, alpha=0.35, color=ACCENT)
    lim = [y_test.min() / lakh, y_test.max() / lakh]
    ax.plot(lim, lim, color=MARK, lw=1.2)
    ax.set(xscale="log", yscale="log", xlabel="Actual price (₹ lakh)", ylabel="Predicted price (₹ lakh)",
           title="Predicted vs actual (test set, log scale)")
    _save(fig, report_dir / "predicted_vs_actual.png")

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.hist(np.clip((pred - y_test) / y_test * 100, -60, 60), bins=50, color=ACCENT, alpha=0.9)
    ax.axvline(0, color=MARK, lw=1.5)
    ax.set(xlabel="Error (% of actual price)", ylabel="Properties", title="Error distribution (test set)")
    _save(fig, report_dir / "error_distribution.png")

    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh([f["feature"] for f in top], [f["importance"] / lakh for f in top], color=ACCENT)
    ax.set(xlabel="Increase in error (₹ lakh) when shuffled", title="Permutation importance")
    _save(fig, report_dir / "feature_importance.png")

    cities = sorted(by_city, key=lambda c: by_city[c]["median_ape"])
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ax.barh(cities, [by_city[c]["median_ape"] for c in cities], color=ACCENT)
    ax.set(xlabel="Median error (% of price)", title="Accuracy by city (test set)")
    _save(fig, report_dir / "error_by_city.png")


def train(df, model_dir=MODEL_DIR, report_dir=REPORT_DIR, quick=False, cv_folds=5,
          make_plots=True, data_source="synthetic", tune=True) -> dict:
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    kf = KFold(cv_folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"mae": "neg_mean_absolute_error", "r2": "r2"}

    # 1. Compare candidate models with cross-validation on the training split only.
    estimators = dict(candidate_models(quick))
    cv_results = {}

    def score(name, estimator):
        s = cross_validate(build_model(estimator), X_train, y_train, cv=kf, scoring=scoring)
        cv_results[name] = {"mae_mean": float(-s["test_mae"].mean()), "mae_std": float(s["test_mae"].std()),
                            "r2_mean": float(s["test_r2"].mean())}
        log.info("CV  %-26s MAE %-12s R2 %.3f", name, format_inr(cv_results[name]["mae_mean"]),
                 cv_results[name]["r2_mean"])

    for name, estimator in estimators.items():
        score(name, estimator)

    # 2. Tune gradient boosting, then score the tuned version on the same folds.
    best_params = None
    if tune and not quick:
        log.info("Tuning gradient boosting (randomized search)...")
        search = RandomizedSearchCV(build_model(gradient_boosting()), SEARCH_SPACE, n_iter=8, cv=3,
                                    scoring="neg_mean_absolute_error", random_state=RANDOM_STATE, n_jobs=1)
        search.fit(X_train, y_train)
        best_params = {k.removeprefix(SEARCH_PREFIX): v for k, v in search.best_params_.items()}
        estimators["Gradient boosting (tuned)"] = gradient_boosting(**best_params)
        score("Gradient boosting (tuned)", estimators["Gradient boosting (tuned)"])

    best_name = min(cv_results, key=lambda n: cv_results[n]["mae_mean"])
    log.info("Selected: %s", best_name)

    # 3. Calibrate an 80% prediction interval from out-of-fold ratios (actual / predicted).
    best = build_model(estimators[best_name])
    oof = cross_val_predict(best, X_train, y_train, cv=kf)
    lower, upper = np.quantile(y_train.to_numpy() / oof, [0.10, 0.90])

    # 4. Fit on the training split, then evaluate once on the untouched test split.
    best.fit(X_train, y_train)
    pred = best.predict(X_test)
    test_metrics = regression_metrics(y_test, pred)
    inside = (y_test >= pred * lower) & (y_test <= pred * upper)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    baseline_mae = float(mean_absolute_error(y_test, baseline.predict(X_test)))
    log.info("TEST MAE %s | R2 %.3f | median error %.1f%% | interval coverage %.0f%%",
             format_inr(test_metrics["mae"]), test_metrics["r2"], test_metrics["median_ape"], inside.mean() * 100)

    by_city = {}
    for city in CITIES:
        mask = (X_test["city"] == city).to_numpy()
        if mask.sum() >= 5:
            by_city[city] = {"n": int(mask.sum()),
                             "median_ape": float(np.median(np.abs(pred[mask] - y_test[mask]) / y_test[mask] * 100)),
                             "coverage": float(inside[mask].mean())}

    # 5. Explain: permutation importance on raw input columns.
    pi = permutation_importance(best, X_test, y_test, scoring="neg_mean_absolute_error",
                                n_repeats=3 if quick else 5, random_state=RANDOM_STATE)
    importance = sorted(({"feature": f, "importance": float(v)} for f, v in zip(FEATURES, pi.importances_mean)),
                        key=lambda d: d["importance"], reverse=True)

    engineered = add_features(X_train)
    ranges = {c: [float(X_train[c].min()), float(X_train[c].max())] for c in ("area_sqft", "age_years")}
    ranges["area_per_bhk"] = [float(engineered["area_per_bhk"].quantile(0.005)),
                              float(engineered["area_per_bhk"].quantile(0.995))]

    metrics = {
        "model_name": best_name, "best_params": best_params,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "data_source": data_source,
        "n_rows": int(len(df)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "cv_results": cv_results, "test_metrics": test_metrics, "baseline_test_mae": baseline_mae,
        "interval": {"level": 0.8, "lower_ratio": float(lower), "upper_ratio": float(upper),
                     "test_coverage": float(inside.mean())},
        "by_city": by_city, "feature_ranges": ranges, "feature_importance": importance,
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, model_dir / "model.joblib", compress=3)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if make_plots:
        _plots(y_test.to_numpy(), pred, importance, by_city, report_dir)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the house price model.")
    parser.add_argument("--data", default=str(DATA_PATH), help="CSV with the project's columns")
    parser.add_argument("--quick", action="store_true", help="smaller models, no tuning")
    parser.add_argument("--no-tune", action="store_true", help="skip hyperparameter search")
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    path = Path(args.data)
    if not path.exists():
        if path == DATA_PATH:
            log.info("No dataset found; generating synthetic data at %s", path)
            path.parent.mkdir(parents=True, exist_ok=True)
            generate().to_csv(path, index=False)
        else:
            raise SystemExit(f"Data file not found: {path}")
    source = "synthetic" if path == DATA_PATH else path.name
    train(load_data(path), quick=args.quick, cv_folds=args.cv_folds, data_source=source, tune=not args.no_tune)
    log.info("Saved model to %s and metrics to %s", MODEL_PATH, METRICS_PATH)


if __name__ == "__main__":
    main()
