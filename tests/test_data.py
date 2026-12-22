from config import CITIES, FEATURES, TARGET
from src.formatting import format_inr, group_indian
from src.generate_data import generate


def test_columns_and_size():
    df = generate(400)
    assert len(df) == 400 and set(FEATURES + [TARGET]) <= set(df.columns)


def test_prices_positive_and_deterministic():
    a, b = generate(300, seed=1), generate(300, seed=1)
    assert (a[TARGET] >= 500000).all() and a.equals(b)


def test_floor_never_above_building_height():
    df = generate(2000)
    assert (df["floor"] <= df["total_floors"]).all()


def test_mumbai_costs_more_than_ludhiana_per_sqft():
    df = generate(8000)
    df["ppsf"] = df[TARGET] / df["area_sqft"]
    assert df[df.city == "Mumbai"].ppsf.median() > 2 * df[df.city == "Ludhiana"].ppsf.median()
    assert set(df.city) == set(CITIES)


def test_has_missing_values_for_imputers():
    assert generate(3000)["age_years"].isna().any()


def test_inr_formatting():
    assert format_inr(8_550_000) == "₹85.5 Lakh"
    assert format_inr(12_500_000) == "₹1.25 Cr"
    assert format_inr(9_996_000) == "₹1.00 Cr"
    assert format_inr(45_000) == "₹45,000"
    assert group_indian(8_550_000) == "85,50,000"
    assert group_indian(123_456_789) == "12,34,56,789"
    assert group_indian(999) == "999"
