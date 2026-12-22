"""Generate a synthetic Indian housing dataset (prices in INR).

Why synthetic? It keeps the project self-contained and lets us document the price
formula. City price levels are rounded, illustrative figures (see config.CITY_PROFILE),
not market data. To train on real listings, see docs/USING_REAL_DATA.md.
"""
import argparse
import logging

import numpy as np
import pandas as pd

from config import CITIES, CITY_PROFILE, DATA_PATH, RANDOM_STATE

log = logging.getLogger(__name__)

TIER_MULT = {"Premium": 1.45, "Mid-range": 1.00, "Budget": 0.72}
TYPE_MULT = {"Apartment": 1.00, "Builder Floor": 1.03, "Independent House": 0.95, "Villa": 1.30}
FURNISH_MULT = {"Unfurnished": 1.00, "Semi-Furnished": 1.03, "Furnished": 1.07}
BHK_MULT = {1: 1.08, 2: 1.03, 3: 1.00, 4: 0.97, 5: 0.94, 6: 0.92}
MEAN_AREA = {1: 560, 2: 950, 3: 1450, 4: 2300, 5: 3800, 6: 5200}
PARKING_MULT = {0: 0.96, 1: 1.00, 2: 1.03, 3: 1.05}


def generate(n_rows: int = 15000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    city = rng.choice(CITIES, n_rows, p=[CITY_PROFILE[c]["weight"] for c in CITIES])
    tier = rng.choice(list(TIER_MULT), n_rows, p=[0.20, 0.50, 0.30])
    ptype = rng.choice(list(TYPE_MULT), n_rows, p=[0.62, 0.14, 0.17, 0.07])
    bhk = rng.choice([1, 2, 3, 4, 5], n_rows, p=[0.12, 0.38, 0.32, 0.14, 0.04])

    house_like = np.isin(ptype, ["Independent House", "Villa"])
    area = rng.normal(np.array([MEAN_AREA[b] for b in bhk]), np.array([MEAN_AREA[b] for b in bhk]) * 0.15)
    area = area * np.where(house_like, 1.3, 1.0) * np.where(city == "Mumbai", 0.8, 1.0)
    area = np.clip(area, 300, 9000).round().astype(int)
    bathrooms = np.clip(bhk + rng.choice([-1, 0, 0, 1], n_rows), 1, 6)
    age = np.clip(rng.gamma(2, 6, n_rows), 0, 45).astype(int)

    tall = np.array([CITY_PROFILE[c]["tall"] for c in city])
    total = np.zeros(n_rows, dtype=int)
    for i in range(n_rows):
        if ptype[i] == "Apartment":
            options = [5, 7, 10, 14, 20, 30, 40] if tall[i] else [3, 4, 5, 7, 10, 14]
            total[i] = rng.choice(options)
        elif ptype[i] == "Builder Floor":
            total[i] = rng.choice([2, 3, 4])
        else:
            total[i] = rng.choice([0, 1, 2], p=[0.25, 0.5, 0.25]) if ptype[i] == "Independent House" \
                else rng.choice([1, 2, 3])
    floor = np.where(house_like, 0, (rng.random(n_rows) * (total + 1)).astype(int))

    lift_p = np.where((ptype == "Apartment") & (total >= 4), 0.92, np.where(ptype == "Apartment", 0.10, 0.03))
    has_lift = (rng.random(n_rows) < lift_p).astype(int)
    gated_p = {"Apartment": 0.60, "Builder Floor": 0.20, "Independent House": 0.15, "Villa": 0.90}
    gated = (rng.random(n_rows) < np.array([gated_p[p] for p in ptype])).astype(int)
    metro_ok = np.array([CITY_PROFILE[c]["metro"] for c in city])
    near_metro = ((rng.random(n_rows) < 0.30) & metro_ok).astype(int)
    furnishing = rng.choice(list(FURNISH_MULT), n_rows, p=[0.35, 0.45, 0.20])
    parking = rng.choice([0, 1, 2, 3], n_rows, p=[0.12, 0.45, 0.35, 0.08])

    ppsf = np.array([CITY_PROFILE[c]["ppsf"] for c in city], dtype=float)
    mult = (
        np.array([TIER_MULT[t] for t in tier]) * np.array([TYPE_MULT[p] for p in ptype])
        * np.maximum(1 - 0.011 * age, 0.62)
        * np.array([FURNISH_MULT[f] for f in furnishing])
        * np.array([BHK_MULT[b] for b in bhk])
        * np.array([PARKING_MULT[p] for p in parking])
        * np.where(ptype == "Apartment", 1 + 0.008 * np.minimum(floor, 15) - 0.04 * (floor == 0), 1.0)
        * np.where((has_lift == 0) & (floor >= 3), 0.92, 1.0)
        * np.where(gated == 1, 1.06, 1.0)
        * np.where(near_metro == 1, 1.05, 1.0)
        * np.exp(rng.normal(0, 0.10, n_rows))
    )
    price = np.maximum(area * ppsf * mult, 500000)
    price = (np.round(price / 50000) * 50000).astype(int)

    df = pd.DataFrame({
        "city": city, "locality_tier": tier, "property_type": ptype, "area_sqft": area,
        "bhk": bhk, "bathrooms": bathrooms, "floor": floor, "total_floors": total,
        "age_years": age, "furnishing": furnishing, "parking": parking,
        "has_lift": has_lift, "gated_society": gated, "near_metro": near_metro, "price": price,
    })
    # Real listings are messy: blank out ~2% of two optional columns.
    for col in ("age_years", "parking"):
        df[col] = df[col].astype(float)
        df.loc[rng.random(n_rows) < 0.02, col] = np.nan
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--out", default=str(DATA_PATH))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = generate(args.rows, args.seed)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    log.info("Wrote %d rows to %s", len(df), args.out)


if __name__ == "__main__":
    main()
