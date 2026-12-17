"""Préparation des données et construction des modèles."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["age", "tenure", "monthly_charges"]
CATEGORICAL_FEATURES = ["gender"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churn"
SEED = 42


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remplit les valeurs manquantes (médiane ou mode) sans modifier l'entrée.
    La cible n'est jamais modifiée.

    L'entraînement n'utilise pas cette fonction : les imputeurs du pipeline
    apprennent uniquement sur le train, ce qui évite la fuite de données.
    """
    df = df.copy()
    for col in df.columns.drop(TARGET, errors="ignore"):
        if not df[col].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0])
    return df


def split_data(df: pd.DataFrame):
    """Découpage 80/20 stratifié, identique pour l'entraînement et le drift."""
    return train_test_split(
        df, test_size=0.2, stratify=df[TARGET], random_state=SEED
    )


def _build_pipeline(classifier) -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def build_model(**params) -> Pipeline:
    """Pipeline Random Forest."""
    return _build_pipeline(RandomForestClassifier(random_state=SEED, **params))


def build_baseline() -> Pipeline:
    """Régression logistique : la référence simple à battre."""
    return _build_pipeline(LogisticRegression(max_iter=1000))
