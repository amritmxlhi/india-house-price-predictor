# Architecture

## Overview

```
 generate_data.py ──► data/india_houses.csv ──► train.py ──► models/model.joblib
                                              │        models/metrics.json
                                              └──────► reports/*.png

 Browser ──► Flask (app.py) ──► validation.py ──► predict.py ──► model.joblib
    ▲                                                │
    └────────────── JSON: price, low, high ◄─────────┘
```

Training is offline and run by the developer. Serving is online: the app loads the saved model and metrics once at startup and keeps them in memory.

## Components

| Component | Responsibility |
|---|---|
| `config.py` | Paths, column lists, validation bounds, reference year. Every other module imports from here. |
| `src/generate_data.py` | Creates the synthetic dataset from a documented formula. Seeded, so it’s reproducible. |
| `src/features.py` | `add_features`: computes `area_per_bhk`, `bath_per_bhk` and `floor_ratio`. |
| `src/pipeline.py` | Builds one scikit-learn estimator: feature engineering, preprocessing, regressor, wrapped to predict log(price). |
| `src/train.py` | Split, cross-validate candidates, tune gradient boosting, calibrate the interval, evaluate on test (overall and per city), compute importance, save artifacts. |
| `src/formatting.py` | Lakh/crore and Indian digit grouping (`85,50,000`). The browser has a matching JavaScript version. |
| `src/validation.py` | Turns untrusted JSON into clean numbers or a field-by-field error map. |
| `src/predict.py` | `Predictor`: loads artifacts, validates, predicts, rounds to the nearest ₹10,000, and adds price per sq ft, what-if changes, the 15-city comparison and warnings. |
| `app.py` | `create_app()` factory, routes, security headers, error handling. |
| `templates/`, `static/` | The single-page UI; JavaScript calls `/api/predict`. |

## Key design decisions

**One pipeline object for everything.** Feature engineering and preprocessing are inside the saved estimator. The app passes raw columns in, so there is no second copy of the preprocessing code that could disagree with training.

**Log-price target.** Indian property prices span ₹10 Lakh to ₹50 Crore, and errors are proportional to price. Modeling log(price) gives better fits and makes the interval a simple ratio.

**Interval from out-of-fold ratios.** The 80% range comes from cross-validated predictions on training data, not from the test set, so test coverage (80%) is an honest check rather than a restatement.

**Tuning stays inside training data.** The randomized search uses only the training split, and the tuned model is scored on the same folds as the others. The test set is untouched until the end.

**What-if and city comparison reuse the model.** One batch call re-prices the same property with a single input changed (or in each city). Options that make no sense are skipped: lifts for houses, metro access in cities without a metro. The results show what the model learned, not causation.

**Model is trained on the training split only.** The saved model is the one that was evaluated, so reported metrics describe it exactly. The trade-off is that 20% of the data isn’t used for the final fit.

**Application factory.** `create_app(model_path, metrics_path)` lets tests point the app at a temporary model, or at a missing one to test the 503 path.

**Defensive serving.** Strict validation with plain-language messages, a 16 KB request limit, no internal errors leaked, `X-Content-Type-Options` and `X-Frame-Options` headers, and out-of-range warnings instead of silent extrapolation.

**UI renders with `textContent`.** Server values are never inserted as HTML.

## Request flow for `POST /api/predict`

1. Parse JSON (`silent=True`; a bad body becomes a validation error, not a crash).
2. `validate_payload` checks types, bounds, whole numbers, the allowed choices and cross-field rules (floor vs building height).
3. Build a one-row DataFrame in the training column order.
4. `model.predict` returns a price (inverse-transformed from log).
5. Multiply by the stored interval ratios for low and high; round to ₹10,000. Re-price the property for the what-if list and for each city in one batch.
6. Compare inputs to training ranges for warnings; return JSON.

## Extending

- **New city:** add it to `CITY_PROFILE` in `config.py`, regenerate data (or add real rows), retrain.
- **New feature:** add it to the `config.py` lists and `FIELD_SPECS`, compute it in `features.py` if derived, add a form field, retrain.
- **New model:** add it to `candidate_models()` in `pipeline.py`.
- **New data:** see `docs/USING_REAL_DATA.md`.
