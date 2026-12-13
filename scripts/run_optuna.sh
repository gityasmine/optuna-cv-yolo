#!/usr/bin/env bash
set -e

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"

echo "[run_optuna] Lancement de l'étude Optuna (n_trials=10)..."
python -m src.optuna_yolo --n-trials 10 --exp-prefix optuna_yolo
echo "[run_optuna] Étude Optuna terminée."
