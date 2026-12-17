
import pytest

from src.make_dataset import make_dataset
from src.preprocessing import FEATURES, TARGET, build_model

@pytest.fixture(scope="session")
def small_model():
    """
    Petit modèle entraîné en 1 seconde.
    Les tests ne dépendent ni de MLflow ni du réseau.
    """

    df = make_dataset(n=300, seed=0)

    return build_model(
        n_estimators=10,
        max_depth=3
    ).fit(df[FEATURES], df[TARGET])
