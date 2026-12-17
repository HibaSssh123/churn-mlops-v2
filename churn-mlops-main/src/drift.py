"""
Détecte la dérive des données (data drift) avec Evidently.

Sans --current, on SIMULE des données de production (prix en hausse,
clients plus récents) car le projet n'a pas de vraies données de production.
"""
import argparse
from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.preprocessing import FEATURES, split_data

REPORT_PATH = Path("metrics/drift_report.html")


def simulate_drift(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["monthly_charges"] = (df["monthly_charges"] * 1.25).round(2)
    df["tenure"] = (df["tenure"] * 0.5).astype(int)
    return df


def main(current_path: str | None = None) -> list[str]:
    train, test = split_data(pd.read_csv("data/raw.csv"))
    reference = train[FEATURES]
    if current_path:
        current = pd.read_csv(current_path)[FEATURES]
    else:
        current = simulate_drift(test[FEATURES])

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    report.save_html(str(REPORT_PATH))

    table = next(
        m["result"] for m in report.as_dict()["metrics"]
        if "drift_by_columns" in m["result"]
    )
    drifted = [
        col for col, res in table["drift_by_columns"].items()
        if res["drift_detected"]
    ]
    print(f"Colonnes en dérive : {drifted or 'aucune'}")
    print(f"Rapport : {REPORT_PATH}")
    return drifted


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", help="CSV des données récentes")
    main(parser.parse_args().current)
