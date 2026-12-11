import numpy as np
import pandas as pd
import pytest

from src.data import CAT_FEATURES, NUM_FEATURES, TARGET
from src.pipeline import build_pipeline


def make_listings(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.5, 0.3, n),
        "accommodates": rng.integers(1, 7, n),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 5, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["Westminster", "Camden", "Hackney"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
    })
    df.loc[[0, 5], "bedrooms"] = np.nan   # пропуски, чтобы проверить импьютеры
    df.loc[3, "room_type"] = np.nan
    df[TARGET] = 50 + 30 * df["accommodates"] + rng.normal(0, 10, n)
    return df


@pytest.fixture
def listings() -> pd.DataFrame:
    return make_listings()


@pytest.fixture
def fitted_pipeline(listings):
    pipe = build_pipeline(alpha=1.0)
    pipe.fit(listings[NUM_FEATURES + CAT_FEATURES], listings[TARGET])
    return pipe
