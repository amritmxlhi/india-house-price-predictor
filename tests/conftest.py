import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app  # noqa: E402
from src.generate_data import generate  # noqa: E402
from src.train import train  # noqa: E402

VALID = {
    "city": "Bengaluru", "locality_tier": "Mid-range", "property_type": "Apartment",
    "area_sqft": 1200, "bhk": 2, "bathrooms": 2, "floor": 4, "total_floors": 10,
    "age_years": 5, "furnishing": "Semi-Furnished", "parking": 1,
    "has_lift": True, "gated_society": True, "near_metro": False,
}


@pytest.fixture(scope="session")
def valid_payload():
    return dict(VALID)


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    train(generate(3000), model_dir=out, report_dir=out / "reports", quick=True, cv_folds=3)
    return out


@pytest.fixture(scope="session")
def client(trained_dir):
    app = create_app(trained_dir / "model.joblib", trained_dir / "metrics.json")
    app.config["TESTING"] = True
    return app.test_client()
