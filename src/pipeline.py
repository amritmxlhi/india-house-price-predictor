"""Model pipeline: feature engineering -> preprocessing -> regressor (on log price)."""
import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from config import BINARY_INPUTS, CATEGORICAL_INPUTS, NUMERIC_INPUTS, RANDOM_STATE
from src.features import add_features

MODEL_NUMERIC = NUMERIC_INPUTS + ["area_per_bhk", "bath_per_bhk", "floor_ratio"]
SEARCH_PREFIX = "regressor__model__"


def build_model(estimator):
    preprocess = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), MODEL_NUMERIC),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY_INPUTS),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             CATEGORICAL_INPUTS),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    inner = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", preprocess),
        ("model", estimator),
    ])
    # Prices are right-skewed and errors are proportional, so model log(price).
    return TransformedTargetRegressor(regressor=inner, func=np.log1p, inverse_func=np.expm1)


def gradient_boosting(quick: bool = False, **params):
    defaults = {"max_iter": 150 if quick else 500, "learning_rate": 0.06, "random_state": RANDOM_STATE}
    return HistGradientBoostingRegressor(**{**defaults, **params})


def candidate_models(quick: bool = False) -> dict:
    return {
        "Ridge regression": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=60 if quick else 250, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient boosting": gradient_boosting(quick),
    }


# Search space for tuning gradient boosting (names are relative to the estimator).
SEARCH_SPACE = {
    SEARCH_PREFIX + "learning_rate": [0.03, 0.05, 0.08, 0.12],
    SEARCH_PREFIX + "max_leaf_nodes": [15, 31, 63],
    SEARCH_PREFIX + "min_samples_leaf": [10, 20, 40],
    SEARCH_PREFIX + "l2_regularization": [0.0, 0.1, 1.0],
    SEARCH_PREFIX + "max_iter": [300, 500, 800],
}
