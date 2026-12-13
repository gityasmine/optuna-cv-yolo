"""Évalue sur le split TEST les poids d'un ou plusieurs runs MLflow et y ajoute
les métriques test_* (utilisé pour le meilleur run de la grille ; le meilleur
trial Optuna est évalué à la fin de optuna_yolo.py).

Exemple : python -m src.evaluate_test --experiment cv_yolo_tiny --run-name yolo_e5_416
"""
import argparse
import os
from pathlib import Path

import mlflow

from src.yolo_core import evaluate_on_test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", default="cv_yolo_tiny")
    p.add_argument("--run-name", required=True)
    a = p.parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    exp = mlflow.get_experiment_by_name(a.experiment)
    runs = mlflow.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{a.run_name}'",
                              order_by=["start_time DESC"], max_results=1)
    run = runs.iloc[0]
    weights = Path(run["params.yolo_run_dir"]) / "weights" / "best.pt"
    test = evaluate_on_test(str(weights), imgsz=int(run["params.imgsz"]))
    client = mlflow.MlflowClient()
    for k, v in test.items():
        client.log_metric(run.run_id, k, v)
    print(a.run_name, run.run_id[:8], test)


if __name__ == "__main__":
    main()
