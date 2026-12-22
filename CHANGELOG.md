# Changelog

## 1.0.0 (2026-12-22)

First public release.

- Indian market: 15 cities, locality tiers, property types, BHK, floors, amenities; prices in INR shown as lakh and crore.
- scikit-learn 1.10; tuned gradient boosting selected by cross-validation.
- Flask web app and JSON API with price range, price per sq ft, what-if changes and a 15-city comparison.
- Real-data benchmark on a public 5,214-listing dataset (`python -m src.benchmark_real`).
- 38 tests, GitHub Actions CI (Python 3.10–3.12), model card and API documentation.
