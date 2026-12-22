# Model card: India house price estimator

## Summary

Regression model that estimates an Indian residential property’s price in rupees from 14 inputs, with an 80% likely range. Selected model: tuned gradient boosting (`HistGradientBoostingRegressor`, scikit-learn 1.10.0) predicting log(price).

## Intended use

- Learning, demos and portfolio use; exploring how city, size, floor, age and amenities relate to price in a controlled setting.
- Not for valuation, pricing a sale, negotiating, lending, insurance, tax or any decision involving real money or housing.

## Training data

15,000 synthetic properties (seed 42) from `src/generate_data.py`: 15 cities, 3 locality tiers, 4 property types, 1–5 BHK, ages 0–45 years, about 2% missing in age and parking. City price levels (₹4,800 to ₹22,000 per sq ft for a mid-range, average-age apartment) are rounded illustrative figures chosen by the author, not market data or quotes. No personal data.

Training range: built-up area 300–7,090 sq ft; age 0–45 years; 292–986 sq ft per BHK (0.5th–99.5th percentile).

## Inputs and output

Inputs: city, locality tier, property type, built-up area, BHK, bathrooms, floor, floors in building, age (optional), furnishing, parking (optional), lift, gated society, near metro. Output: estimated price, low and high values of an 80% range (rounded to ₹10,000), price per sq ft, the largest what-if changes, and the same property priced in all 15 cities.

## Evaluation

80/20 split; test set of 3,000 properties, used once.

| Metric | Value |
|---|---|
| MAE | ₹11.3 Lakh |
| RMSE | ₹18.8 Lakh |
| R² | 0.965 |
| MAPE | 8.9% |
| Median absolute % error | 7.3% |
| Baseline MAE (always predict the median) | ₹63.7 Lakh |
| 80% interval coverage on test | 79.5% |

Cross-validation on training data (5 folds, MAE): ridge ₹14.0 Lakh; random forest ₹15.8 Lakh; gradient boosting ₹11.6 Lakh; tuned gradient boosting ₹11.4 Lakh. Tuned settings: learning rate 0.03, 15 leaf nodes, minimum 10 samples per leaf, L2 regularization 0.1, up to 800 iterations.

Permutation importance (error added when shuffled): area ₹57.4 Lakh, city ₹47.1 Lakh, locality tier ₹25.8 Lakh, age ₹6.6 Lakh, property type ₹3.2 Lakh, floor ₹1.1 Lakh, BHK ₹1.0 Lakh; all other inputs under ₹1 Lakh.

By city (test set, median error / interval coverage):

| City | n | Median error | Coverage |
|---|---|---|---|
| Noida | 176 | 6.2% | 82% |
| Pune | 254 | 6.4% | 83% |
| Ludhiana | 120 | 6.7% | 78% |
| Kolkata | 194 | 6.8% | 81% |
| Chennai | 207 | 6.8% | 81% |
| Kochi | 119 | 7.2% | 78% |
| Mumbai | 290 | 7.2% | 81% |
| Bengaluru | 376 | 7.3% | 79% |
| Gurugram | 168 | 7.5% | 74% |
| Chandigarh | 120 | 7.5% | 82% |
| Ahmedabad | 156 | 7.5% | 79% |
| Hyderabad | 269 | 7.7% | 78% |
| Delhi | 320 | 7.9% | 80% |
| Jaipur | 114 | 8.0% | 77% |
| Lucknow | 117 | 8.6% | 74% |

These come from one training run; a retrained model will differ slightly. Small city samples (about 115–375 properties) mean a few percentage points of noise.

## Limitations and risks

- **Synthetic truth.** The pipeline recovers the pattern it was given. Real listings have asking-versus-sale gaps, negotiation, black-money components, stale listings and data-entry errors that this data doesn’t model.
- **Missing real-world drivers.** Builder reputation, RERA registration, title and litigation, carpet versus super built-up area, road width, facing, view, school and employment access, and market timing.
- **Coarse location.** A city and a user-chosen locality tier stand in for micro-markets that can differ several-fold within one city.
- **What-if and city comparison** reflect patterns in the synthetic data. They are not causal claims or quotes for a real property in another city.
- **Extrapolation.** Tree models flatten beyond the training range. The app warns for unusual area, age and area per BHK.
- **Interval calibration** holds on average, not for every segment (see the city table).
- **Fairness.** Real housing prices reflect historical and social inequities (including by locality, community and developer). Before training on real data, check inputs for proxies of protected characteristics and compare errors across segments.

## Maintenance

Retrain with `python -m src.train` and compare `models/metrics.json` between runs. With real data, monitor input drift and error over time and retrain on fresh listings. The artifact records the scikit-learn version; load it with the same version or retrain.
