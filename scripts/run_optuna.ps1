$env:MLFLOW_TRACKING_URI = "http://localhost:5000"

Write-Host "[run_optuna] Lancement de l'étude Optuna (n_trials=10)..."
python -m src.optuna_yolo --n-trials 10 --exp-prefix optuna_yolo
Write-Host "[run_optuna] Étude Optuna terminée."
