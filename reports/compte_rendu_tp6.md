# TP6 – Compte-rendu : grille vs Optuna (YOLO tiny)

**Yasmine JAOU** · FIA5 · MLOps · Année universitaire 2026-2027

## 1. Contexte

- **Dataset** : `tiny_coco`, classe *person*, avec 40 images d'entraînement, 10 de validation et 10 de test (320×320). Il est construit par `dvc repro` et versionné par DVC (remote MinIO `s3://mlops-dvc`).
- **Modèle** : YOLOv8n pré-entraîné sur COCO, affiné avec l'optimiseur SGD, batch 8, seed 42.
- **Métrique principale** : **mAP50-95 sur la validation**. Elle est plus exigeante que le mAP50, car elle tient compte de la précision des boîtes. C'est elle qu'Optuna maximise.
  - Le mAP50 est loggé à côté.
  - Le **test** n'est utilisé qu'à la fin, pour départager les finalistes.
- **Tracking** : MLflow 2.22, avec les artefacts dans MinIO.
  - expérience `cv_yolo_tiny` pour le baseline et la grille ;
  - expérience `cv_yolo_tiny_optuna` pour l'étude : un run parent, et un run enfant par trial.

Données brutes : [`docs/captures/02_grille_vs_optuna.txt`](../docs/captures/02_grille_vs_optuna.txt) et [`reports/optuna/trials.csv`](optuna/trials.csv).

## 2. Grille (`scripts/run_grid.sh`)

Espace : `epochs ∈ {3, 5}` × `imgsz ∈ {320, 416}`, avec `lr0 = 0.005` fixe. Cela fait **4 runs, pour 86 s d'entraînement cumulé**.

| Run | epochs | imgsz | val mAP50 | **val mAP50-95** | test mAP50-95 | test rappel |
|---|---|---|---|---|---|---|
| yolo_e3_320 | 3 | 320 | 0.710 | 0.519 | 0.428 | 0.553 |
| **yolo_e3_416** | 3 | 416 | 0.784 | **0.615** | 0.453 | 0.660 |
| yolo_e5_320 | 5 | 320 | 0.697 | 0.511 | 0.425 | 0.553 |
| yolo_e5_416 | 5 | 416 | 0.778 | 0.589 | 0.481 | 0.689 |

- **Meilleur run en validation : `yolo_e3_416`**, avec un mAP50-95 de 0.615.
- Le baseline `yolo_baseline_optuna` (3 epochs, 320 px) donne exactement les mêmes métriques que `yolo_e3_320` : l'entraînement est reproductible.

## 3. Optuna (`scripts/run_optuna.sh`)

- **Budget** : 10 trials, soit **145 s d'entraînement cumulé**. 7 trials sont allés au bout, 3 ont été arrêtés par le pruning.
- **Espace de recherche** : `epochs ∈ [2, 6]`, `imgsz ∈ {320, 416, 512}` et `lr0 ∈ [1e-3, 2e-2]` en échelle logarithmique. Il est volontairement plus large que la grille : le `lr0` et une taille de 512 px s'ajoutent.
- **Sampler** : TPE (bayésien), avec seed 42. Les 4 premiers trials sont tirés au hasard, puis TPE oriente les suivants.
- **Pruner** : `MedianPruner`. Après 3 trials complets, un trial est arrêté si son mAP50-95 de validation, rapporté à chaque epoch par un callback Ultralytics, passe sous la médiane des trials précédents au même epoch.

| Trial | epochs | imgsz | lr0 | état | val mAP50-95 |
|---|---|---|---|---|---|
| 0 | 3 | 320 | 0.0016 | complet | 0.535 |
| 1 | 2 | 416 | 0.0083 | complet | 0.595 |
| 2 | 2 | 320 | 0.0017 | complet | 0.541 |
| 3 | 2 | 416 | 0.0024 | complet | 0.597 |
| 4 | 6 | 512 | 0.0183 | complet | 0.467 |
| **5** | **5** | **416** | **0.0040** | complet | **0.605** |
| 6 | 6 | 416 | 0.0052 | complet | 0.571 |
| 7 | 4 | 512 | 0.0045 | **pruné** (epoch 2) | (0.594 à l'epoch 2) |
| 8 | 5 | 416 | 0.0192 | **pruné** (epoch 2) | (0.543 à l'epoch 2) |
| 9 | 4 | 416 | 0.0010 | **pruné** (epoch 3) | (0.597 à l'epoch 3) |

**Meilleur trial : #5** (5 epochs, 416 px, lr0 0.0040), avec un mAP50-95 de validation de 0.605. Sur le test : mAP50 0.747, **mAP50-95 0.483**, précision 0.833, **rappel 0.702**.

Ce que montrent les graphiques Optuna :

| | |
|---|---|
| ![Historique](../docs/captures/optuna_optimization_history.png) | ![Importances](../docs/captures/optuna_param_importances.png) |

- **`imgsz` est le paramètre le plus important** (importance 0.68) : 416 px bat nettement 320 px.
  - 512 px ne fait pas mieux. Mais l'unique trial complet à 512 px (#4) avait aussi le `lr0` le plus élevé (0.018), et l'autre (#7) a été pruné. **L'effet de 512 px n'est donc pas réellement mesuré.**
- **Un `lr0` trop élevé dégrade le modèle** (importance 0.26) : les trials #4 et #8, autour de 0.018-0.019, sont les pires.
- **Les epochs comptent peu** (importance 0.06) : à 416 px, 2 epochs donnent déjà 0.597. Le modèle COCO pré-entraîné sait déjà détecter les personnes, et l'affinage sur 40 images ajoute peu.

## 4. Réponses aux questions

### Pour 5 à 10 essais, Optuna trouve-t-il mieux que la petite grille ?

**Il trouve des résultats équivalents, pas meilleurs.**

- **En validation, la grille reste devant.** `yolo_e3_416` obtient 0.615, contre 0.605 pour le meilleur trial Optuna.
- **À budget égal (4 essais), la grille gagne aussi.** Le meilleur des 4 premiers trials Optuna atteint 0.597. C'est logique : ces 4 premiers trials sont tirés au hasard dans un espace plus large, alors que la grille fixe d'emblée un `lr0` raisonnable.
- **Sur le test, les deux approches sont à égalité** : 0.483 pour Optuna (#5) contre 0.481 pour la grille (`yolo_e5_416`). Ces deux configurations sont d'ailleurs presque identiques.
- **Le gagnant de la grille en validation déçoit sur le test** : `yolo_e3_416` n'y fait que 0.453. Un écart de 0.01 sur 10 images de validation n'est que du bruit.

### Avantages d'Optuna par rapport à une grille naïve

1. **Il passe à l'échelle.** Ajouter `lr0` comme dimension continue est impossible proprement avec une grille, dont le nombre de combinaisons explose. Optuna garde un budget fixe de N trials, quel que soit le nombre de paramètres.
2. **Il dit ce qui compte.** L'importance des paramètres et les graphiques en coupe ont montré en 10 trials que `imgsz` domine, qu'un `lr0` élevé nuit et que les epochs comptent peu. La grille ne pouvait pas le montrer pour `lr0`.
3. **Le pruning économise du calcul.** Les 3 trials élagués (4 ou 5 epochs prévues) ont été arrêtés après 2 ou 3 epochs, en 7 à 12 s, alors qu'un trial complet de 5 epochs à 416 px prend environ 19 s. Sur un vrai entraînement, en heures de GPU, c'est le principal gain.
4. **Il s'intègre bien à une démarche MLOps.**
   - L'étude est **persistante** (SQLite) : on peut la reprendre en ajoutant des trials.
   - Elle est **reproductible** : sampler et entraînement ont une seed fixe, et l'étude relancée a donné exactement les mêmes 10 trials.
   - Elle est **tracée** : chaque trial est un run MLflow relié au run de l'étude.
   - Elle est **automatisable** : un job CI/CT peut la lancer et lire `best_params`.

### Risques et limites

- **Sur-apprentissage sur le jeu de validation.** Optuna optimise la validation au plus près, alors qu'ici elle ne compte que 10 images. Plus on fait de trials, plus on risque de trouver une configuration chanceuse sur ces 10 images (voir `yolo_e3_416` : 0.615 en validation, 0.453 en test). Les remèdes :
  - un jeu de validation plus grand, ou une validation croisée ;
  - un jeu de test jamais utilisé pour choisir ;
  - plusieurs seeds par trial.
- **Temps et coût GPU.** Chaque trial est un entraînement complet. 10 trials coûtent environ 1,7 fois la grille, et le temps croît avec `imgsz` et les epochs (trial #4 : 38 s).
- **Pruning trop agressif.** Sur 2 à 6 epochs, une courbe d'apprentissage est très bruitée. Un trial peut être arrêté alors qu'il aurait fini bon : le #9 était à 0.597 à l'epoch 3, au niveau des meilleurs. Il faudrait des entraînements plus longs ou un `n_warmup_steps` plus élevé.
- **Budget trop faible pour TPE.** Avec 10 trials, dont 4 aléatoires, TPE n'a guidé que 6 essais. Il lui faut habituellement plusieurs dizaines de trials pour bien modéliser l'espace.
- **Espace de recherche mal borné.** La borne haute du `lr0` (0.02) a coûté deux trials quasi perdus.

## 5. Décision

**Configuration retenue pour Staging : trial Optuna #5**, c'est-à-dire `epochs=5, imgsz=416, lr0=0.004`, SGD, seed 42 (run MLflow `6aba45e9…`).

- **Score** : meilleur mAP50-95 de test (0.483) et meilleur rappel de test (0.702) parmi tous les modèles évalués. La perte de précision est modeste (0.833).
- **Cohérence** : c'est aussi la configuration la plus proche de ce que la grille et Optuna désignent tous deux (5 epochs, 416 px, `lr0` entre 0.004 et 0.005). Le choix ne repose donc pas sur un seul chiffre chanceux.
- **Pourquoi pas `yolo_e3_416`** : premier en validation, mais nettement moins bon en test (0.453), probablement un effet du bruit sur 10 images.
- **Limite honnête** : le test a servi à départager les finalistes. Ce n'est donc plus une mesure totalement indépendante. Avant toute promotion en Production, il faudrait un nouveau jeu de test, plus grand.
- **Inférence** : à 416 px, compter environ 29 ms par image sur le CPU d'un M1 (mesure du TP4), contre 19,5 ms à 320 px.

## 6. Discussion : Optuna dans un contexte MLOps

- **Réutilisation** : `src/yolo_core.py` est partagé par le baseline, la grille et Optuna. La fonction objectif n'est qu'une couche fine (choix des paramètres, puis entraînement, puis métrique). Le même code pourrait devenir un step ZenML (TP5).
- **Tracking** : chaque trial est un run MLflow complet (paramètres, courbes par epoch, plots, poids `best.pt` dans MinIO), regroupé sous un run « étude ». Ce dernier porte l'espace de recherche, les meilleurs paramètres et les graphiques Optuna. Le statut `KILLED` distingue les trials élagués des vrais échecs.
- **Automatisation** : un job planifié de CT pourrait relancer l'étude quand les données changent (`dvc.lock`), avec quelques trials de plus. Il comparerait ensuite le meilleur trial au modèle en Staging sur un jeu de test figé, et enregistrerait le gagnant dans le Model Registry.
