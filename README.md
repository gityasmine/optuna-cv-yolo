# TP6 – Optimisation des hyperparamètres avec Optuna (YOLO tiny + MLflow)

**Yasmine JAOU** · FIA5 · MLOps · Année universitaire 2026-2027

Dépôt : https://github.com/gityasmine/optuna-cv-yolo
(importé, avec son historique, du dépôt de départ `gitlab.com/tps_mlops/optuna-cv-yolo`)

## Livrables

| Livrable | Emplacement |
|---|---|
| **Compte-rendu** (contexte, grille, Optuna, décision, discussion, réponses aux 3 questions) | [`reports/compte_rendu_tp6.md`](reports/compte_rendu_tp6.md) |
| Capture : comparaison des runs grille + Optuna dans MLflow | [`docs/captures/mlflow_comparaison_grille_optuna.jpg`](docs/captures/mlflow_comparaison_grille_optuna.jpg) |
| Capture : détail d'un run Optuna (hyperparamètres, métriques) | [`docs/captures/mlflow_detail_trial5.jpg`](docs/captures/mlflow_detail_trial5.jpg) |
| Graphiques Optuna (historique, importances, coupes, coordonnées parallèles) | [`docs/captures/optuna_*.png`](docs/captures) |
| Tableau complet de tous les runs + liste des trials | [`docs/captures/02_grille_vs_optuna.txt`](docs/captures/02_grille_vs_optuna.txt), [`reports/optuna/trials.csv`](reports/optuna/trials.csv) |

## Résultat en bref

| | Grille (4 runs, 86 s) | Optuna (10 trials, 145 s, 3 prunés) |
|---|---|---|
| Espace | epochs {3,5} × imgsz {320,416}, lr0 = 0.005 | epochs [2,6] × imgsz {320,416,512} × lr0 [1e-3, 2e-2] (log) |
| Meilleur en validation (mAP50-95) | `yolo_e3_416` : **0.615** | trial #5 (e5, 416, lr0 0.004) : 0.605 |
| Test (mAP50-95 / rappel) | `yolo_e3_416` : 0.453 / 0.660 ; `yolo_e5_416` : 0.481 / 0.689 | trial #5 : **0.483 / 0.702** |

- **Optuna fait jeu égal avec la grille, sans la battre.**
- **Optuna a montré ce qui compte vraiment** : `imgsz` d'abord, puis un `lr0` à ne pas pousser trop haut. Les epochs comptent peu.
- **Retenu pour Staging : trial #5**, soit `epochs=5, imgsz=416, lr0=0.004`. Le raisonnement complet est dans le [compte-rendu](reports/compte_rendu_tp6.md).

![Comparaison grille + Optuna](docs/captures/mlflow_comparaison_grille_optuna.jpg)

![Détail du trial 5](docs/captures/mlflow_detail_trial5.jpg)

## Procédure d'exécution

```bash
# 0. Environnement (Python 3.11)
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 1. Infrastructure : MLflow 2.22 + MinIO
printf 'MLFLOW_PORT=5001\n' > .env        # macOS : le port 5000 est pris par le Récepteur AirPlay
docker compose up -d --build
export MLFLOW_TRACKING_URI=http://localhost:5001

# 2. Données (DVC, remote MinIO)
dvc repro                                  # construit data/tiny_coco
dvc remote add -d storage s3://mlops-dvc
dvc remote modify storage endpointurl http://localhost:9000
dvc remote modify storage use_ssl false
dvc remote modify --local storage access_key_id minio
dvc remote modify --local storage secret_access_key minio12345
dvc push

# 3. Baseline, grille, Optuna
python -m src.train_cv --epochs 3 --imgsz 320 --exp-name yolo_baseline_optuna --source baseline
bash scripts/run_grid.sh
bash scripts/run_optuna.sh                 # 10 trials ; relancer reprend l'étude (SQLite)

# 4. Évaluation sur le test d'un run de la grille (pour la comparaison finale)
python -m src.evaluate_test --run-name yolo_e5_416
```

Les métriques sont dans MLflow (http://localhost:5001) :
- expérience **`cv_yolo_tiny`** : baseline et grille ;
- expérience **`cv_yolo_tiny_optuna`** : un run parent `study_yolo_tiny_tpe` et un run enfant par trial.

Les trials élagués par le pruning ont le statut `KILLED`. Les graphiques Optuna sont dans les artefacts du run parent et dans `reports/optuna/`.

> MLflow refuse les parenthèses dans les noms de métriques. `metrics/mAP50(B)` et `metrics/mAP50-95(B)` d'Ultralytics sont donc loggées sous les noms `mAP50` et `mAP50-95`, avec en plus `precision`, `recall`, les courbes `epoch/*` et, pour les runs évalués, `test_*`.

## Ce que j'ai modifié dans le dépôt de départ

| Problème | Correction |
|---|---|
| Artefacts MLflow sur **AWS S3**, avec des identifiants `VOTRE_ID` / `VOTRE_TOKEN` à remplir, et image `salahgo/mlflow:v4` | **MinIO** local (le sujet l'autorise : « S3/MinIO ») et image MLflow 2.22.4 + boto3. Le ZenML Server, inutile dans ce TP, est retiré. |
| `optimizer=auto` d'Ultralytics ignorait `lr0` | SGD imposé. Sans cela, Optuna n'aurait rien pu apprendre sur `lr0`. |
| Le paramètre `yolo_run_dir` pointait vers un dossier inexistant (`runs/train/<nom>`), et aucun plot ni poids n'était loggé | Vrai dossier (`trainer.save_dir`), plots et `best.pt` loggés dans MinIO. Logique commune à tous les scripts dans [`src/yolo_core.py`](src/yolo_core.py). |
| `configs/tiny_coco.yaml` utilisait `test: images/val` | Utilisation de `data/tiny_coco.yaml` (vrai split test). |
| Optuna : 8 combinaisons seulement, sampler non seedé, ni pruning, ni persistance | Espace avec `lr0` (log) et 512 px, **TPE seedé**, **MedianPruner** branché sur un callback Ultralytics par epoch, étude en **SQLite**, **run MLflow parent** avec graphiques et CSV, meilleur trial évalué sur le test. |
| Les trials prunés apparaissaient « Failed » dans MLflow | Statut `KILLED` + tag `optuna_state=PRUNED`. |
| `dvc.yaml` dépendait de `data/coco128`, non suivi | Dépend du seul script de génération. |
| `MLFLOW_TRACKING_URI` codé en dur à `:5000` dans les scripts | Valeur de l'environnement, avec `:5000` par défaut. |

Les fichiers ZenML hérités du TP5 (`src/zenml_*`, `scripts/run_zenml_*`) sont laissés tels quels. Le sujet indique qu'ils ne servent pas dans ce TP.
