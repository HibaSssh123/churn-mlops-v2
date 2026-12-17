"""Génère un jeu de données synthétique de churn."""
import numpy as np
import pandas as pd

def make_dataset(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 81, n)
    gender = rng.choice(["M", "F", "Other"], n, p=[0.48, 0.48, 0.04])
    tenure = rng.integers(0, 73, n)
    monthly_charges = np.round(rng.uniform(20, 120, n), 2)

    # Le churn augmente avec le prix et baisse avec l'ancienneté et l'âge
    logit = (
        -1.0
        + 0.035 * (monthly_charges - 70)
        - 0.06 * (tenure - 36)
        - 0.02 * (age - 45)
    )

    churn = (rng.random(n) < (1 / (1 + np.exp(-logit)))).astype(int)

    return pd.DataFrame({
        "age": age,
        "gender": gender,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "churn": churn
    })

if __name__ == "__main__":
    df = make_dataset()
    df.to_csv("data/raw.csv", index=False)

    print(
        f"data/raw.csv : {len(df)} lignes, "
        f"taux de churn = {df['churn'].mean():.1%}"
    )
