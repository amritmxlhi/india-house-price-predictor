import json

import pytest

from src.predict import Predictor


def predictor(d):
    return Predictor(d / "model.joblib", d / "metrics.json")


def test_metrics_file_written(trained_dir):
    metrics = json.loads((trained_dir / "metrics.json").read_text())
    assert metrics["test_metrics"]["r2"] > 0.8
    assert metrics["test_metrics"]["mae"] < metrics["baseline_test_mae"]


def test_prediction_shape(trained_dir, valid_payload):
    out = predictor(trained_dir).predict(valid_payload)
    assert out["low"] <= out["price"] <= out["high"]
    assert out["price_per_sqft"] > 1000
    assert len(out["city_comparison"]) == 15
    assert sum(i["selected"] for i in out["city_comparison"]) == 1


def test_bigger_property_costs_more(trained_dir, valid_payload):
    p = predictor(trained_dir)
    small = p.predict({**valid_payload, "area_sqft": 800, "bhk": 2})["price"]
    large = p.predict({**valid_payload, "area_sqft": 1800, "bhk": 2})["price"]
    assert large > small


def test_mumbai_costs_more_than_ludhiana(trained_dir, valid_payload):
    p = predictor(trained_dir)
    assert p.predict({**valid_payload, "city": "Mumbai"})["price"] > \
           1.5 * p.predict({**valid_payload, "city": "Ludhiana"})["price"]


def test_premium_costs_more_than_budget(trained_dir, valid_payload):
    p = predictor(trained_dir)
    assert p.predict({**valid_payload, "locality_tier": "Premium"})["price"] > \
           p.predict({**valid_payload, "locality_tier": "Budget"})["price"]


def test_what_if_items_are_sorted_and_labelled(trained_dir, valid_payload):
    items = predictor(trained_dir).predict(valid_payload)["what_if"]
    assert len(items) <= 4
    assert all(i["label"] for i in items)
    assert [abs(i["delta"]) for i in items] == sorted((abs(i["delta"]) for i in items), reverse=True)


def test_what_if_skips_metro_where_none_and_lift_for_houses(trained_dir, valid_payload):
    out = predictor(trained_dir).predict({**valid_payload, "city": "Ludhiana", "property_type": "Independent House",
                                          "floor": 0, "total_floors": 1, "has_lift": False})
    labels = " ".join(i["label"] for i in out["what_if"])
    assert "metro" not in labels and "lift" not in labels


def test_unusual_area_per_bhk_warns(trained_dir, valid_payload):
    out = predictor(trained_dir).predict({**valid_payload, "area_sqft": 6000, "bhk": 1, "bathrooms": 1})
    assert out["warnings"]


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "x.joblib", tmp_path / "x.json")
