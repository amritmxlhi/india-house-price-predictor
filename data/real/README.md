# Real data

## `india_housing_public.csv`

5,224 listings across 10 cities (Mumbai, Delhi, Bengaluru, Hyderabad, Chennai, Pune, Ahmedabad, Kolkata, Jaipur, Chandigarh), after removing 29 exact duplicates.

| Column | Meaning |
|---|---|
| `city`, `locality` | City and locality name |
| `area_sqft` | Area in sq ft |
| `bhk`, `bathrooms`, `floor`, `age_years` | Property details |
| `price` | Price in rupees (converted from lakh) |

**Source:** the `india-housing-datasets` package on PyPI by Vishal Baghel, MIT licence, https://github.com/Rvbaghel/india_housing_datasets. Rebuild the file with `pip install india-housing-datasets` then `python -m src.prepare_real_data`. Column names were mapped to this project's naming and prices converted to rupees; values were not otherwise changed.

**Caveats.** The package doesn't document how the listings were collected, so treat this as a public sample, not audited market data. Some rows have implausible prices per sq ft; the benchmark drops those with under ₹1,000 or over ₹1,50,000 per sq ft (10 rows). There is no property type, furnishing, amenity or locality-tier information, which is why the benchmark is a smaller model than the app's.

The original MIT licence text applies to this data: copyright (c) 2025 Vishal Baghel.
