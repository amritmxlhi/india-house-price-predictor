"""Feature engineering. Lives inside the model pipeline so training and serving match."""
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["area_per_bhk"] = df["area_sqft"] / df["bhk"].clip(lower=1)
    df["bath_per_bhk"] = df["bathrooms"] / df["bhk"].clip(lower=1)
    df["floor_ratio"] = df["floor"] / df["total_floors"].clip(lower=1)
    return df
