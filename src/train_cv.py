"""Un entraînement YOLO tiny tracé dans MLflow (baseline et grille, comme au TP4).

Exemple : python -m src.train_cv --epochs 3 --imgsz 320 --exp-name yolo_baseline_optuna
(--exp-name est le nom du RUN ; l'expérience MLflow est --experiment, cv_yolo_tiny par défaut)
"""
import argparse
import os

import mlflow

from src.yolo_core import DATA_YAML, train_and_log


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO tiny with MLflow tracking.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--lr0", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--optimizer", default="SGD")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--data", default=DATA_YAML)
    p.add_argument("--exp-name", default="yolo_run", help="Nom du run MLflow")
    p.add_argument("--experiment", default="cv_yolo_tiny", help="Expérience MLflow")
    p.add_argument("--source", default="manual", help="Tag 'source' (baseline / grid)")
    return p.parse_args()


def main():
    args = parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=args.exp_name):
        mlflow.set_tag("source", args.source)
        out = train_and_log(epochs=args.epochs, imgsz=args.imgsz, lr0=args.lr0, seed=args.seed,
                            model_name=args.model, optimizer=args.optimizer, data=args.data,
                            run_name=args.exp_name)
    print("Métriques (validation) :", out["metrics"])


if __name__ == "__main__":
    main()
