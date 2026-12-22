"""Central configuration shared by data generation, training and the web app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

DATA_PATH = DATA_DIR / "india_houses.csv"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
TARGET = "price"  # in Indian rupees (INR)

# Approximate mid-range price per built-up sq ft (INR) for an average-age, mid-tier
# locality apartment, plus how common each city is in the generated data.
# These are illustrative round numbers, not market quotes. Edit them to experiment.
CITY_PROFILE = {
    "Mumbai":     {"ppsf": 22000, "weight": 0.10, "metro": True,  "tall": True},
    "Delhi":      {"ppsf": 12000, "weight": 0.10, "metro": True,  "tall": False},
    "Gurugram":   {"ppsf": 10500, "weight": 0.06, "metro": True,  "tall": True},
    "Noida":      {"ppsf": 7500,  "weight": 0.06, "metro": True,  "tall": True},
    "Bengaluru":  {"ppsf": 9000,  "weight": 0.12, "metro": True,  "tall": True},
    "Hyderabad":  {"ppsf": 8000,  "weight": 0.09, "metro": True,  "tall": True},
    "Pune":       {"ppsf": 8000,  "weight": 0.09, "metro": True,  "tall": True},
    "Chennai":    {"ppsf": 7500,  "weight": 0.07, "metro": True,  "tall": False},
    "Kolkata":    {"ppsf": 6500,  "weight": 0.06, "metro": True,  "tall": False},
    "Ahmedabad":  {"ppsf": 5500,  "weight": 0.05, "metro": True,  "tall": False},
    "Chandigarh": {"ppsf": 8000,  "weight": 0.04, "metro": False, "tall": False},
    "Ludhiana":   {"ppsf": 4800,  "weight": 0.04, "metro": False, "tall": False},
    "Jaipur":     {"ppsf": 5000,  "weight": 0.04, "metro": True,  "tall": False},
    "Lucknow":    {"ppsf": 5200,  "weight": 0.04, "metro": True,  "tall": False},
    "Kochi":      {"ppsf": 6000,  "weight": 0.04, "metro": True,  "tall": False},
}
CITIES = list(CITY_PROFILE)
LOCALITY_TIERS = ["Premium", "Mid-range", "Budget"]
PROPERTY_TYPES = ["Apartment", "Builder Floor", "Independent House", "Villa"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]

NUMERIC_INPUTS = ["area_sqft", "bhk", "bathrooms", "floor", "total_floors", "age_years", "parking"]
BINARY_INPUTS = ["has_lift", "gated_society", "near_metro"]
CATEGORICAL_INPUTS = ["city", "locality_tier", "property_type", "furnishing"]
FEATURES = NUMERIC_INPUTS + BINARY_INPUTS + CATEGORICAL_INPUTS
CHOICES = {
    "city": CITIES, "locality_tier": LOCALITY_TIERS,
    "property_type": PROPERTY_TYPES, "furnishing": FURNISHING,
}

# Hard validation bounds for the API. kind: int = whole number.
FIELD_SPECS = {
    "area_sqft":    {"label": "Built-up area (sq ft)",   "min": 250, "max": 10000, "kind": "int", "required": True},
    "bhk":          {"label": "BHK",                      "min": 1,   "max": 7,     "kind": "int", "required": True},
    "bathrooms":    {"label": "Bathrooms",                "min": 1,   "max": 8,     "kind": "int", "required": True},
    "floor":        {"label": "Floor",                    "min": 0,   "max": 80,    "kind": "int", "required": True},
    "total_floors": {"label": "Floors in building",       "min": 0,   "max": 80,    "kind": "int", "required": True},
    "age_years":    {"label": "Age of property (years)",  "min": 0,   "max": 60,    "kind": "int", "required": False},
    "parking":      {"label": "Car parking spots",        "min": 0,   "max": 5,     "kind": "int", "required": False},
}
