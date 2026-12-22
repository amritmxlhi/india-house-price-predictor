import math

import pytest

from src.validation import ValidationError, validate_payload


def test_valid_payload(valid_payload):
    clean = validate_payload(valid_payload)
    assert clean["area_sqft"] == 1200 and clean["has_lift"] == 1 and clean["near_metro"] == 0


def test_optional_fields_become_nan(valid_payload):
    clean = validate_payload({**valid_payload, "age_years": "", "parking": None})
    assert math.isnan(clean["age_years"]) and math.isnan(clean["parking"])


def test_required_field_missing(valid_payload):
    payload = {k: v for k, v in valid_payload.items() if k != "bhk"}
    with pytest.raises(ValidationError) as exc:
        validate_payload(payload)
    assert "bhk" in exc.value.errors


@pytest.mark.parametrize("field,value", [
    ("area_sqft", 50), ("area_sqft", "abc"), ("bhk", 2.5), ("bhk", 0),
    ("city", "Atlantis"), ("furnishing", "Maybe"), ("property_type", "Castle"),
    ("has_lift", "maybe"), ("total_floors", 500),
])
def test_bad_values_rejected(valid_payload, field, value):
    with pytest.raises(ValidationError) as exc:
        validate_payload({**valid_payload, field: value})
    assert field in exc.value.errors


def test_floor_above_building_rejected(valid_payload):
    with pytest.raises(ValidationError) as exc:
        validate_payload({**valid_payload, "floor": 12, "total_floors": 10})
    assert "floor" in exc.value.errors


def test_non_dict_rejected():
    with pytest.raises(ValidationError):
        validate_payload([1, 2, 3])


def test_numbers_with_commas_accepted(valid_payload):
    assert validate_payload({**valid_payload, "area_sqft": "1,500"})["area_sqft"] == 1500
