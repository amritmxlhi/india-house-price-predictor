# Using real Indian listing data

The model trains on any CSV that has the columns below. Public listing datasets (for example from Kaggle, built from sites like Magicbricks, 99acres or Housing.com) rarely match them exactly, so you map them first. Check each dataset’s licence before using or sharing it.

## Required columns

`city, locality_tier, property_type, area_sqft, bhk, bathrooms, floor, total_floors, age_years, furnishing, parking, has_lift, gated_society, near_metro, price`

- `price` must be in rupees (not lakh or crore).
- `city` should be one of the names in `config.CITY_PROFILE`. Add cities there if yours are missing.
- Allowed values: `locality_tier` = Premium / Mid-range / Budget; `property_type` = Apartment / Builder Floor / Independent House / Villa; `furnishing` = Unfurnished / Semi-Furnished / Furnished. Edit `config.py` if your data uses other categories.
- `age_years` and `parking` may be blank. The others should be filled.
- Use built-up (not carpet) area consistently. If your data has carpet area, multiply by roughly 1.2–1.4 and note that you did.

## Example mapping with pandas

This is a template. Column names on the left are placeholders; replace them with your file’s.

```python
import pandas as pd

raw = pd.read_csv("listings.csv")
df = pd.DataFrame({
    "city": raw["City"],
    "property_type": raw["Type"].map({"Flat": "Apartment", "House": "Independent House"}),
    "area_sqft": raw["Area"],
    "bhk": raw["BHK"],
    "bathrooms": raw["Bathroom"],
    "floor": raw["Floor"],
    "total_floors": raw["TotalFloors"],
    "furnishing": raw["Furnishing"].map({"Unfurnished": "Unfurnished",
                                         "Semi-Furnished": "Semi-Furnished",
                                         "Furnished": "Furnished"}),
    "price": raw["Price"],                      # in rupees
})

# Missing amenities: use 0 and accept that the model can't learn them from this data.
for col in ("parking", "has_lift", "gated_society", "near_metro"):
    df[col] = 0
df["age_years"] = float("nan")

# Locality tier: rank price per sq ft within each city into thirds.
ppsf = df["price"] / df["area_sqft"]
rank = ppsf.groupby(df["city"]).rank(pct=True)
df["locality_tier"] = pd.cut(rank, [0, 1/3, 2/3, 1], labels=["Budget", "Mid-range", "Premium"]).astype(str)

df = df.dropna(subset=["city", "property_type", "area_sqft", "bhk", "price"])
df.to_csv("data/my_listings.csv", index=False)
```

Deriving `locality_tier` from price per sq ft puts part of the answer into an input, which makes accuracy look better than it will be for a new listing. Prefer a tier from a real source, such as a locality rating or circle-rate band.

## Train and check

```bash
python -m src.train --data data/my_listings.csv
```

Then read `models/metrics.json` and `reports/`:

- Compare `test_metrics.mae` with `baseline_test_mae`. Real data is noisier, so expect lower R² than the synthetic result.
- Look at `by_city` for cities with few rows; their errors and interval coverage are unreliable.
- Remove duplicate listings and obvious outliers (for example a price entered in lakh) before training, or the model will learn them.
- If most amenity columns are constant, the “what would change the price” list will be empty or misleading. Hide those inputs or collect the data.
