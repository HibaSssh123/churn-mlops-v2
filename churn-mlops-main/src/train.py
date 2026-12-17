"""Entraîne, compare et sauvegarde le modèle de churn (MLflow + Optuna)."""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_val_score,
)

from src.preprocessing import (
    FEATURES, SEED, TARGET, build_baseline, build_model, split_data,
)

N_TRIALS = 30
MIN_AUC = 0.75  # quality gate
REGISTRY_NAME = "churn"
MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("metrics/metrics.json")


def best_threshold(y_true, proba) -> float:
    """Seuil de décision qui maximise le F1."""
    thresholds = np.linspace(0.1, 0.9, 81)
    scores = [f1_score(y_true, proba >= t) for t in thresholds]
    return round(float(thresholds[int(np.argmax(scores))]), 2)


def passes_quality_gate(auc: float) -> bool:
    return auc >= MIN_AUC


def promote(model, threshold: float) -> str:
    """
    Enregistre le modèle dans le Model Registry, lui donne l'alias
    @production, puis exporte cette version pour l'API.
    """
    info = mlflow.sklearn.log_model(
        model, "model", registered_model_name=REGISTRY_NAME
    )
    version = info.registered_model_version
    client = MlflowClient()
    client.set_model_version_tag(
        REGISTRY_NAME, version, "threshold", str(threshold)
    )
    client.set_registered_model_alias(REGISTRY_NAME, "production", version)

    production = mlflow.sklearn.load_model(
        f"models:/{REGISTRY_NAME}@production"
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": production, "threshold": threshold}, MODEL_PATH)
    return version


def main(data_path: str = "data/raw.csv") -> dict:
    train, test = split_data(pd.read_csv(data_path))
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def cv_auc(model) -> float:
        return cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc"
        ).mean()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("churn")

    # 1. Référence : régression logistique
    baseline_auc = cv_auc(build_baseline())
    with mlflow.start_run(run_name="logistic_regression"):
        mlflow.log_metric("cv_roc_auc", baseline_auc)

    # 2. Random Forest, hyperparamètres cherchés par Optuna
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
        }
        score = cv_auc(build_model(**params))
        with mlflow.start_run(run_name=f"rf_trial_{trial.number}"):
            mlflow.log_params(params)
            mlflow.log_metric("cv_roc_auc", score)
        return score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    study.optimize(objective, n_trials=N_TRIALS)

    # 3. On garde le meilleur en validation croisée (le test reste intact)
    if study.best_value > baseline_auc:
        name, model = "random_forest", build_model(**study.best_params)
    else:
        name, model = "logistic_regression", build_baseline()

    # 4. Seuil choisi sur le train seulement
    oof_proba = cross_val_predict(
        model, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    threshold = best_threshold(y_train, oof_proba)

    # 5. Évaluation finale sur le test
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = proba >= threshold
    metrics = {
        "model": name,
        "threshold": threshold,
        "cv_roc_auc_logistic_regression": round(float(baseline_auc), 4),
        "cv_roc_auc_random_forest": round(float(study.best_value), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "test_precision": round(float(precision_score(y_test, pred)), 4),
        "test_recall": round(float(recall_score(y_test, pred)), 4),
        "test_f1": round(float(f1_score(y_test, pred)), 4),
    }

    METRICS_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    with mlflow.start_run(run_name="final_model"):
        mlflow.log_param("model", name)
        mlflow.log_metrics(
            {k: v for k, v in metrics.items() if k != "model"}
        )
        # 6. Quality gate, puis Model Registry
        if not passes_quality_gate(metrics["test_roc_auc"]):
            raise SystemExit(
                f"Quality gate : AUC {metrics['test_roc_auc']} < {MIN_AUC}, "
                "modèle non promu."
            )
        version = promote(model, threshold)
        print(f"Quality gate OK : version {version} promue @production")

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
