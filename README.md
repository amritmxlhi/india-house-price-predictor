# India House Price Predictor

[![CI](https://github.com/YOUR_USERNAME/india-house-price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/india-house-price-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-orange) ![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end machine learning project for Indian property prices: generate data, compare and tune models, evaluate them honestly, and serve the best one through a web app and JSON API. Prices are in rupees and shown in lakh and crore.

Choose a city, locality, property type, size, floor, age and amenities. You get an estimate with an 80% likely range, what would change the price, and the same property priced in 14 other cities.

| Item | Result (held-out test set, 3,000 properties) |
|---|---|
| Selected model | Gradient boosting, tuned, on log(price) |
| R² | 0.965 |
| Mean absolute error | ₹11.3 Lakh (a naive median baseline: ₹63.7 Lakh) |
| Median error | 7.3% of price |
| 80% interval coverage | 79.5% |
| scikit-learn | 1.10.0 |

> The data is synthetic (see [Data](#data)). City price levels are rounded, illustrative figures, not market quotes, so these results show how well the pipeline recovers a known pattern, not how it would do on real listings. To train on real listings, see [`docs/USING_REAL_DATA.md`](docs/USING_REAL_DATA.md).

## Contents

1. [What’s new in this version](#whats-new-in-this-version)
2. [Quick start](#quick-start)
3. [Project structure](#project-structure)
4. [Data](#data)
5. [How the model is built](#how-the-model-is-built)
6. [Results](#results) and [real-data benchmark](#real-data-benchmark)
7. [Web app and API](#web-app-and-api)
8. [Testing](#testing)
9. [Live demo](#live-demo) and [deployment](#deployment)
10. [Troubleshooting](#troubleshooting)
11. [Limitations](#limitations)
12. [Future work](#future-work)
13. [Contributing and licence](#contributing-and-licence)

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/API.md`](docs/API.md), [`docs/USING_REAL_DATA.md`](docs/USING_REAL_DATA.md).

## What’s new in this version

- **Indian market.** 15 cities (Mumbai to Ludhiana), locality tiers, property types (apartment, builder floor, independent house, villa), BHK, floors, lift, gated society, metro access, furnishing and parking. Prices in INR, shown as lakh and crore with Indian digit grouping.
- **scikit-learn 1.10.** Requirements are `scikit-learn>=1.10`, and the saved model records the version it was trained with.
- **Better model.** Gradient boosting is now tuned with a randomized search, and the tuned model is compared with the others on the same cross-validation folds.
- **More useful answers.** Price per sq ft, a “what would change the price” list, and a same-property comparison across cities.
- **Honest accuracy.** Error and interval coverage are reported per city in `models/metrics.json`.
- **More data and tests.** 15,000 rows, 38 tests.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/YOUR_USERNAME/india-house-price-predictor.git
cd india-house-price-predictor
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                # generates data if needed, trains, saves models/ and reports/
python app.py                      # open http://127.0.0.1:5000
```

Run the commands from the folder that contains `app.py` and `src`. Training takes about 2–3 minutes (tuning is the slow part). Use `--quick` for a 20-second check without tuning, or `--no-tune` to skip only the search.

To create the dataset on its own: `python -m src.generate_data` (options: `--rows`, `--seed`, `--out`).

## Project structure

```
india-house-price-predictor/
├── app.py                 Flask app: UI, /api/predict, /api/metadata, /health
├── config.py              Cities, choices, validation bounds, paths
├── requirements.txt
├── Dockerfile
├── src/
│   ├── generate_data.py   Synthetic Indian dataset generator
│   ├── features.py        Engineered features (area per BHK, floor ratio, …)
│   ├── pipeline.py        Preprocessing + model pipeline, candidate models, search space
│   ├── train.py           CV comparison, tuning, evaluation, interval, plots, saving
│   ├── validation.py      API input validation
│   ├── predict.py         Estimates, what-if changes, city comparison, warnings
│   ├── prepare_real_data.py  Rebuilds the public real-data CSV from its PyPI source
│   ├── benchmark_real.py  Benchmark on the public real-data CSV
│   └── formatting.py      Lakh/crore and Indian digit grouping
├── templates/index.html   Web UI
├── static/                style.css, app.js
├── tests/                 38 pytest tests
├── docs/                  Architecture, model card, API, real-data guide
├── data/                  india_houses.csv (generated); real/ holds the public CSV and its provenance
├── models/                model.joblib + metrics.json (generated)
└── reports/               Evaluation charts (generated)
```

## Data

`src/generate_data.py` creates 15,000 properties from a documented price formula plus noise, so the “truth” is known and nothing needs downloading.

| Column | Meaning |
|---|---|
| `city` | One of 15 cities: Mumbai, Delhi, Gurugram, Noida, Bengaluru, Hyderabad, Pune, Chennai, Kolkata, Ahmedabad, Chandigarh, Ludhiana, Jaipur, Lucknow, Kochi |
| `locality_tier` | Premium, Mid-range or Budget |
| `property_type` | Apartment, Builder Floor, Independent House, Villa |
| `area_sqft` | Built-up area |
| `bhk`, `bathrooms` | Bedrooms and bathrooms |
| `floor`, `total_floors` | Ground floor is 0; a G+10 building has 10 floors |
| `age_years` | Age of the property (about 2% missing) |
| `furnishing` | Unfurnished, Semi-Furnished, Furnished |
| `parking` | Car spots (about 2% missing) |
| `has_lift`, `gated_society`, `near_metro` | 0 or 1 |
| `price` | Target, in INR |

Price is area × a city price per sq ft (for example ₹22,000 for Mumbai, ₹4,800 for Ludhiana) × multipliers for locality, property type, age, furnishing, BHK, parking, floor, lift, gated society and metro access, with about 10% multiplicative noise. Edit `CITY_PROFILE` in `config.py` to change the price levels.

## How the model is built

1. **Split.** 80% train, 20% test. The test set is used once, at the end.
2. **Features.** `area_per_bhk`, `bath_per_bhk` and `floor_ratio` are computed inside the pipeline so training and serving can’t drift apart.
3. **Preprocessing.** Median imputation and scaling for numbers, most-frequent imputation for flags and categories, one-hot encoding for city, locality, property type and furnishing (unknown values ignored).
4. **Log target.** The model predicts log(price) because prices are right-skewed and errors scale with price.
5. **Selection.** Ridge, random forest and gradient boosting are compared with 5-fold cross-validation on the training split. Gradient boosting is then tuned (8 random settings, 3 folds) and the tuned version is scored on the same 5 folds. Lowest mean absolute error wins.
6. **Interval.** Out-of-fold ratios of actual to predicted price give the 10th and 90th percentiles (×0.87 and ×1.15). Applying them to a prediction gives an 80% range. Coverage is checked on the test set.
7. **Explanation.** Permutation importance on the test set; per-prediction “what if” changes come from re-running the model with one input changed.

## Results

| Model | CV mean absolute error | CV R² |
|---|---|---|
| Ridge regression | ₹14.0 Lakh | 0.949 |
| Random forest | ₹15.8 Lakh | 0.913 |
| Gradient boosting | ₹11.6 Lakh | 0.959 |
| **Gradient boosting (tuned)** | **₹11.4 Lakh** | **0.961** |

Test set: MAE ₹11.3 Lakh, RMSE ₹18.8 Lakh, R² 0.965, MAPE 8.9%, median error 7.3%.

Most important inputs (error added when shuffled): built-up area (₹57.4 Lakh), city (₹47.1 Lakh), locality tier (₹25.8 Lakh), then age (₹6.6 Lakh) and property type (₹3.2 Lakh). Everything else is small.

Median error by city ranges from 6.2% (Noida) to 8.6% (Lucknow), and interval coverage from 74% to 83%. Charts are in `reports/`.

![Predicted vs actual](reports/predicted_vs_actual.png)
![Accuracy by city](reports/error_by_city.png)

## Real-data benchmark

The app model trains on synthetic data, which can only show that the pipeline works. To check the same approach on data we didn’t generate, `python -m src.benchmark_real` trains a smaller model on a public dataset of 5,214 listings across 10 cities (source, licence and caveats: [`data/real/README.md`](data/real/README.md)). That data has only city, area, BHK, bathrooms, floor and age, so it can’t use the app’s full feature set.

| Model (test set, 1,043 listings) | MAE | R² | Median error |
|---|---|---|---|
| Median price | ₹1.65 Cr | −0.08 | 52.8% |
| City median price per sq ft × area | ₹1.18 Cr | 0.24 | 32.0% |
| Ridge regression | ₹75.5 Lakh | 0.74 | 20.5% |
| **Gradient boosting** | **₹47.0 Lakh** | **0.87** | **13.2%** |

Real listings are harder than the synthetic data: the typical error is about 13%, not 7%, with far fewer inputs. The package doesn’t document how the listings were collected, so treat the numbers as a sanity check on a public sample, not a claim about the market. The biggest missing input is a real locality signal; prices within one city vary several-fold by micro-market.

## Web app and API

Run `python app.py` and open http://127.0.0.1:5000. The right-hand panel shows:

- the estimate in lakh or crore, the full amount, and the price per sq ft;
- a range bar with the estimate marked;
- warnings when an input is outside what the model has seen, such as an unusual area for the BHK;
- “What would change the price”: the largest effects of furnishing, parking, gated society, lift (apartments and builder floors) and metro access (cities that have one);
- the same property in all 15 cities.

After the first estimate, changing any field re-estimates automatically.

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"city":"Pune","locality_tier":"Premium","property_type":"Apartment",
       "area_sqft":1450,"bhk":3,"bathrooms":3,"floor":12,"total_floors":25,
       "age_years":3,"furnishing":"Semi-Furnished","parking":2,
       "has_lift":true,"gated_society":true,"near_metro":false}'
```

Full reference: [`docs/API.md`](docs/API.md).

## Testing

```bash
python -m pytest -q
```

38 tests cover the generator (including Mumbai pricing above Ludhiana), rupee formatting, input validation, the model (it beats the baseline, bigger and premium properties cost more, warnings and what-if rules) and the API (success, validation errors, non-JSON bodies, 503 when no model). Tests train a small model in a temporary folder and never touch your real `models/`.

## Live demo

The repo includes a [`render.yaml`](render.yaml) Blueprint, so anyone can host their own copy for free and get a public link:

1. Push this repo to GitHub.
2. Sign in at [render.com](https://render.com) with GitHub, then choose **New** > **Blueprint** and select this repo.
3. Click **Apply**. The build installs dependencies, generates the data and trains the model (a few minutes).
4. Render gives you a link like `https://india-house-price-predictor.onrender.com`. Open it in any browser, no setup needed.

Notes: the free plan puts the app to sleep after about 15 minutes without visitors, so the first load can take up to a minute. The hosted build uses `--no-tune` to keep the build fast, so its numbers differ slightly from the tuned results above. Don't put anything private in the app; it has no login.

## Deployment

```bash
gunicorn -b 0.0.0.0:8000 -w 2 app:app          # Linux / macOS
waitress-serve --port=8000 app:app              # Windows
```

Docker (trains during the build):

```bash
docker build -t india-house-price-predictor .
docker run -p 8000:8000 india-house-price-predictor
```

The app is stateless, so scale by adding workers or containers. Put it behind HTTPS and add rate limiting before exposing it publicly.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'src'` | Run commands from the folder containing `app.py` and `src`. Zips sometimes extract into a nested folder. |
| `Model not found` banner in the app | Run `python -m src.train`, then restart the app. |
| Model fails to load after upgrading scikit-learn | Retrain with `python -m src.train`. Saved models are tied to the scikit-learn version that made them. |
| `DLL load failed … Application Control policy` (Windows) | Windows security is blocking a scikit-learn file. Try `Get-ChildItem -Recurse .venv\Lib\site-packages\sklearn \| Unblock-File`, or reinstall scikit-learn, or ask your administrator. Google Colab also works. |

## Limitations

- The app model is trained on synthetic data with illustrative city price levels; the real-data benchmark uses a smaller feature set. It knows nothing about real listings, builder brands, RERA status, carpet versus super built-up area, road width, views, or market cycles.
- “Locality” is a three-way label chosen by the user, not a real micro-market. There is no address or map input.
- “What would change the price” shows what the model learned from the data. It is not proof that adding a feature will raise a real property’s value.
- The interval is calibrated overall and is a little off for some cities (74–83% coverage).
- It is a learning project, not a valuation, and shouldn’t drive buying, selling or lending decisions.

## Future work

- Train on real listings and add micro-market features (coordinates, distance to metro, schools, employment hubs).
- Track listing dates so the model can follow price trends; retrain on a schedule and monitor drift.
- Quantile regression for intervals that adapt to each city and price band; SHAP explanations.
- A rent-estimate mode and a loan or EMI calculator on top of the estimate.

## Contributing and licence

Issues and pull requests are welcome; see [`CONTRIBUTING.md`](CONTRIBUTING.md). CI runs lint and tests on Python 3.10–3.12. Release notes are in [`CHANGELOG.md`](CHANGELOG.md).

Code is released under the [MIT licence](LICENSE). The data in `data/real/` has its own source and licence, described in [`data/real/README.md`](data/real/README.md).
