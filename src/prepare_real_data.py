"""Rebuild data/real/india_housing_public.csv from the public `india-housing-datasets` package.

    pip install india-housing-datasets
    python -m src.prepare_real_data

The package (MIT licence, Vishal Baghel, https://github.com/Rvbaghel/india_housing_datasets)
ships city CSVs with: city, locality, area_sqft, bhk, bath, floor, age_years, price_lakhs.
We convert them to this project's naming and to rupees.
"""
import pandas as pd

from config import DATA_DIR

CITIES = ["mumbai", "delhi", "bangalore", "hyderabad", "chennai", "pune",
          "ahmedabad", "kolkata", "jaipur", "chandigarh"]
OUT = DATA_DIR / "real" / "india_housing_public.csv"


def main() -> None:
    from india_housing_datasets import load_housing  # optional dependency

    raw = pd.concat([load_housing(c) for c in CITIES], ignore_index=True)
    out = pd.DataFrame({
        "city": raw["city"].str.title().replace({"Bangalore": "Bengaluru"}),
        "locality": raw["locality"], "area_sqft": raw["area_sqft"], "bhk": raw["bhk"],
        "bathrooms": raw["bath"], "floor": raw["floor"], "age_years": raw["age_years"],
        "price": (raw["price_lakhs"] * 1e5).round().astype("int64"),
    }).drop_duplicates().reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"Wrote {len(out)} rows to {OUT}")


if __name__ == "__main__":
    main()
