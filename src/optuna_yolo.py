"""Étude Optuna sur YOLO tiny, chaque trial tracé dans MLflow.

- Un run MLflow PARENT par étude (paramètres de l'étude, meilleur résultat, graphiques
  Optuna) et un run ENFANT par trial (hyperparamètres, métriques, plots, poids).
- Sampler TPE (bayésien) avec seed fixe, pruner Median : un trial dont le mAP de
  validation est sous la médiane des trials précédents au même epoch est arrêté.
- L'étude est sauvegardée dans SQLite (optuna_study.db) : on peut la reprendre
  (--n-trials supplémentaires) ou l'ouvrir avec optuna-dashboard.

Exemple : python -m src.optuna_yolo --n-trials 10
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import optuna  # noqa: E402
from optuna.visualization import matplotlib as ovm  # noqa: E402

from src.yolo_core import DATA_YAML, ROOT, evaluate_on_test, train_and_log  # noqa: E402

EXPERIMENT_NAME = "cv_yolo_tiny_optuna"
OBJECTIVE = "mAP50-95"        # métrique de validation maximisée
REPORT_DIR = ROOT / "reports" / "optuna"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optuna + MLflow pour YOLO tiny.")
    p.add_argument("--n-trials", type=int, default=10)
    p.add_argument("--exp-prefix", default="optuna_yolo")
    p.add_argument("--study-name", default="yolo_tiny_tpe")
    p.add_argument("--storage", default=f"sqlite:///{ROOT / 'optuna_study.db'}")
    p.add_argument("--seed", type=int, default=42, help="seed du sampler ET des entraînements")
    p.add_argument("--data", default=DATA_YAML)
    p.add_argument("--model", default="yolov8n.pt")
    return p.parse_args()


def make_objective(args: argparse.Namespace):
    def objective(trial: optuna.Trial) -> float:
        # Espace de recherche
        epochs = trial.suggest_int("epochs", 2, 6)
        imgsz = trial.suggest_categorical("imgsz", [320, 416, 512])
        lr0 = trial.suggest_float("lr0", 1e-3, 2e-2, log=True)
        run_name = f"{args.exp_prefix}_trial{trial.number}_e{epochs}_img{imgsz}_lr{lr0:.4f}"

        def report_epoch(trainer) -> None:
            """Callback Ultralytics (fin d'epoch) -> Optuna : rapport + pruning."""
            value = float(trainer.metrics.get("metrics/mAP50-95(B)", 0.0))
            trial.report(value, step=trainer.epoch)
            if trial.should_prune():
                raise optuna.TrialPruned(f"pruné à l'epoch {trainer.epoch + 1} ({value:.3f})")

        pruned = None
        with mlflow.start_run(run_name=run_name, nested=True) as run:
            mlflow.set_tags({"source": "optuna", "optuna_study": args.study_name,
                             "optuna_trial_number": trial.number})
            try:
                out = train_and_log(epochs=epochs, imgsz=imgsz, lr0=lr0, seed=args.seed,
                                    model_name=args.model, data=args.data, run_name=run_name,
                                    callbacks={"on_fit_epoch_end": report_epoch})
                mlflow.set_tag("optuna_state", "COMPLETE")
            except optuna.TrialPruned as e:
                # On sort proprement du `with` (sinon MLflow marque le run FAILED) ...
                mlflow.set_tag("optuna_state", "PRUNED")
                pruned = e
        if pruned is not None:
            # ... puis le run passe en KILLED : arrêté volontairement, ce n'est pas une erreur.
            mlflow.MlflowClient().set_terminated(run.info.run_id, status="KILLED")
            raise pruned
        trial.set_user_attr("mlflow_run_id", run.info.run_id)
        trial.set_user_attr("weights", out["weights"])
        for k, v in out["metrics"].items():
            trial.set_user_attr(k, v)
        return out["metrics"][OBJECTIVE]

    return objective


def save_plots(study: optuna.Study) -> list[Path]:
    """Graphiques Optuna (PNG) dans reports/optuna/."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plots = {
        "optimization_history.png": ovm.plot_optimization_history,
        "param_importances.png": ovm.plot_param_importances,
        "slice.png": ovm.plot_slice,
        "parallel_coordinate.png": ovm.plot_parallel_coordinate,
    }
    paths = []
    for name, fn in plots.items():
        try:
            ax = fn(study)
            fig = (ax[0] if hasattr(ax, "__len__") else ax).figure
            fig.set_size_inches(10, 5)
            fig.tight_layout()
            fig.savefig(REPORT_DIR / name, dpi=110)
            plt.close(fig)
            paths.append(REPORT_DIR / name)
        except Exception as e:  # ex. importances impossibles avec trop peu de trials
            print(f"[optuna] graphique {name} ignoré : {e}")
    return paths


def main() -> None:
    args = parse_args()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    optuna.logging.set_verbosity(optuna.logging.INFO)

    study = optuna.create_study(
        study_name=args.study_name, storage=args.storage, load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )

    with mlflow.start_run(run_name=f"study_{args.study_name}"):
        mlflow.set_tags({"source": "optuna", "optuna_study": args.study_name, "role": "study"})
        mlflow.log_params({"n_trials": args.n_trials, "sampler": "TPE(seed=%d, startup=4)" % args.seed,
                           "pruner": "Median(startup=3, warmup=1)", "objective": f"val {OBJECTIVE}",
                           "space_epochs": "int[2,6]", "space_imgsz": "[320,416,512]",
                           "space_lr0": "log[1e-3,2e-2]"})

        study.optimize(make_objective(args), n_trials=args.n_trials)

        best = study.best_trial
        states = [t.state.name for t in study.trials]
        mlflow.log_metrics({"best_val_" + OBJECTIVE: best.value,
                            "n_complete": states.count("COMPLETE"),
                            "n_pruned": states.count("PRUNED")})
        mlflow.log_params({f"best_{k}": v for k, v in best.params.items()})
        mlflow.set_tag("best_trial_run_id", best.user_attrs["mlflow_run_id"])

        # Le meilleur trial est évalué UNE fois sur le test (jamais utilisé par Optuna)
        test = evaluate_on_test(best.user_attrs["weights"], imgsz=best.params["imgsz"])
        client = mlflow.MlflowClient()
        for k, v in test.items():
            client.log_metric(best.user_attrs["mlflow_run_id"], k, v)
            mlflow.log_metric("best_" + k, v)

        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        df = study.trials_dataframe(attrs=("number", "value", "params", "state", "duration", "user_attrs"))
        df.to_csv(REPORT_DIR / "trials.csv", index=False)
        mlflow.log_artifact(str(REPORT_DIR / "trials.csv"), artifact_path="optuna")
        for path in save_plots(study):
            mlflow.log_artifact(str(path), artifact_path="optuna")

    print("========== Étude Optuna terminée ==========")
    print(f"Trials : {len(study.trials)} ({states.count('COMPLETE')} complets, {states.count('PRUNED')} prunés)")
    print(f"Meilleur trial #{best.number} : val {OBJECTIVE} = {best.value:.4f}")
    for k, v in best.params.items():
        print(f"  - {k} = {v}")
    print(f"Test du meilleur trial : {test}")


if __name__ == "__main__":
    main()
