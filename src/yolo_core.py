"""Logique d'entraînement / évaluation YOLO partagée par train_cv.py (baseline, grille)
et par optuna_yolo.py (un entraînement par trial Optuna).

Corrections reprises du TP4 :
- optimizer=auto (défaut Ultralytics) ignore lr0 -> on fixe l'optimiseur (SGD) ;
- le dossier de résultats est lu dans model.trainer.save_dir (il change selon la
  version d'Ultralytics) ;
- le callback MLflow d'Ultralytics est désactivé : il ouvre/ferme ses propres runs.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Dict, Optional

import mlflow
import numpy as np
import pandas as pd
from ultralytics import YOLO, settings as yolo_settings

yolo_settings.update({"mlflow": False})

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = str(ROOT / "data/tiny_coco.yaml")   # train / val / test distincts
# Dossier de sortie absolu : sinon Ultralytics utilise son réglage global "runs_dir",
# partagé entre projets (il pointait vers le dossier du TP4).
RUNS_DIR = ROOT / "runs"
PLOTS = ["results.png", "confusion_matrix.png", "BoxPR_curve.png", "BoxF1_curve.png",
         "labels.jpg", "val_batch0_pred.jpg"]
METRIC_COLS = {
    "precision": "metrics/precision(B)",
    "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)",
    "mAP50-95": "metrics/mAP50-95(B)",
}


def set_global_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_and_log(epochs: int = 3, imgsz: int = 320, lr0: float = 0.005, seed: int = 42,
                  batch: int = 8, model_name: str = "yolov8n.pt", optimizer: str = "SGD",
                  data: str = DATA_YAML, run_name: str = "yolo",
                  callbacks: Optional[Dict[str, Callable]] = None) -> Dict:
    """Entraîne YOLO et logge paramètres, métriques et artefacts dans le run MLflow ACTIF.

    Retourne {"metrics": {...}, "weights": chemin de best.pt, "run_dir": ...}.
    """
    assert mlflow.active_run() is not None, "un run MLflow doit être actif"
    set_global_seed(seed)
    mlflow.log_params({"model": model_name, "epochs": epochs, "imgsz": imgsz, "lr0": lr0,
                       "batch": batch, "seed": seed, "optimizer": optimizer, "data": data})
    mlflow.set_tags({"task": "object-detection", "dataset": "tiny_coco_person"})

    model = YOLO(model_name)
    for event, fn in (callbacks or {}).items():   # ex. pruning Optuna à chaque epoch
        model.add_callback(event, fn)
    model.train(data=data, epochs=epochs, imgsz=imgsz, lr0=lr0, optimizer=optimizer,
                batch=batch, seed=seed, project=str(RUNS_DIR), name=run_name, exist_ok=True,
                verbose=False)
    run_dir = Path(model.trainer.save_dir)
    mlflow.log_param("yolo_run_dir", str(run_dir))

    # Métriques par epoch + métriques finales (validation)
    df = pd.read_csv(run_dir / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    for step, row in df.iterrows():
        for col in ["metrics/mAP50(B)", "metrics/mAP50-95(B)", "train/box_loss", "val/box_loss"]:
            if col in row:
                mlflow.log_metric(col.replace("(B)", "").replace("metrics/", "epoch/"),
                                  float(row[col]), step=int(step))
    last = df.iloc[-1]
    metrics = {k: float(last[c]) for k, c in METRIC_COLS.items() if c in last}
    mlflow.log_metrics(metrics)

    for f in PLOTS:
        if (run_dir / f).exists():
            mlflow.log_artifact(str(run_dir / f), artifact_path="yolo_plots")
    weights = run_dir / "weights" / "best.pt"
    mlflow.log_artifact(str(weights), artifact_path="weights")
    return {"metrics": metrics, "weights": str(weights), "run_dir": str(run_dir)}


def evaluate_on_test(weights: str, imgsz: int, data: str = DATA_YAML) -> Dict[str, float]:
    """Évalue des poids sur le split TEST (jamais utilisé pendant l'entraînement)."""
    r = YOLO(weights).val(data=data, split="test", imgsz=imgsz, device="cpu",
                          verbose=False, plots=False)
    return {"test_mAP50": float(r.box.map50), "test_mAP50-95": float(r.box.map),
            "test_precision": float(r.box.mp), "test_recall": float(r.box.mr)}
