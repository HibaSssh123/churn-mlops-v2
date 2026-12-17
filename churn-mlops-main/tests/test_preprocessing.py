import pandas as pd
from src.preprocessing import FEATURES, build_model, clean_data

def test_clean_data_removes_nan():
    df = pd.DataFrame({
        "age": [25, None, 40],
        "churn": [0, 1, 0]
    })
    result = clean_data(df)
    assert result["age"].isna().sum() == 0

def test_clean_data_preserves_shape():
    df = pd.DataFrame({
        "age": [25, 30],
        "churn": [0, 1]
    })
    result = clean_data(df)
    assert len(result) == 2

def test_clean_data_does_not_modify_input():
    df = pd.DataFrame({
        "age": [25, None],
        "churn": [0, 1]
    })
    clean_data(df)
    assert df["age"].isna().sum() == 1

def test_model_handles_unknown_category(small_model):
    X = pd.DataFrame([{
        "age": 30,
        "tenure": 5,
        "monthly_charges": 80.0,
        "gender": "X"
    }])[FEATURES]

    proba = small_model.predict_proba(X)
    assert proba.shape == (1, 2)
