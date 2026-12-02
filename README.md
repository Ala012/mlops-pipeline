# Pipeline MLOps de bout en bout

[![ML pipeline](https://github.com/Ala012/mlops-pipeline/actions/workflows/ml-pipeline.yml/badge.svg)](https://github.com/Ala012/mlops-pipeline/actions/workflows/ml-pipeline.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-13ADC7?logo=dvc&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)

Du jeu de données à un modèle servi en production : entraînement reproductible, suivi des expériences avec MLflow, pipeline versionné avec DVC, contrôle qualité en CI et API de prédiction supervisée par Grafana.

**Cas d'usage** : classer une tumeur du sein comme bénigne ou maligne à partir de 30 mesures cellulaires (jeu *Breast Cancer Wisconsin*, 569 patientes).

![Dashboard Grafana](docs/grafana-model.png)

## Architecture

```mermaid
flowchart LR
    data[(Jeu de données)] --> train[src/train.py<br/>Random Forest]
    train -->|params, métriques, modèle| mlflow[(MLflow)]
    train --> art[artifacts/<br/>model.joblib, metrics.json]
    art --> ci{CI : précision >= 0.93 ?}
    ci -->|oui| img[Image Docker]
    img --> api[FastAPI /predict]
    api -- /metrics --> prom[Prometheus] --> graf[Grafana]
```

## Résultats

| Métrique | Valeur (jeu de test, 20 %) |
|---|---|
| Précision (accuracy) | 0,956 |
| F1 | 0,966 |
| ROC AUC | 0,994 |

## Démarrage rapide

```bash
git clone https://github.com/Ala012/mlops-pipeline.git && cd mlops-pipeline
docker compose --profile demo up --build
```

| Service | Adresse |
|---|---|
| API (Swagger) | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Grafana | http://localhost:3000 (admin / admin), dashboard « Modèle en production » |

Exemple de prédiction :

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"features": {"mean radius": 14.1, "mean texture": 19.3, "...": 0}}'
# {"label": 1, "probability": 0.93}
```
Les 30 features sont attendues ; la liste complète figure dans `/docs`.

## Entraîner et expérimenter

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -r requirements-dev.txt

dvc repro                          # ou : python -m src.train
mlflow ui --backend-store-uri file:./mlruns   # comparer les runs sur http://localhost:5000
pytest -q
```

## Ce que fait le pipeline CI

[`.github/workflows/ml-pipeline.yml`](.github/workflows/ml-pipeline.yml) :
1. lint et tests (entraînement réduit, puis appels réels à l'API) ;
2. entraînement complet avec suivi MLflow ;
3. **garde-fou qualité** : le pipeline échoue si la précision passe sous 0,93 ;
4. publication du modèle comme artefact du run ;
5. build de l'image de service.

## Supervision

| Métrique | Ce qu'elle révèle |
|---|---|
| `model_predictions_total{label}` | part de chaque classe ; un changement brutal signale un problème de données |
| `model_positive_probability` | confiance moyenne du modèle |
| `model_prediction_seconds` | temps d'inférence p50 et p95 |
| `model_errors_total` | requêtes mal formées |
| `model_loaded_timestamp_seconds` | âge du modèle en service |

## Choix techniques

- **Reproductibilité** : graine fixe, découpage stratifié, dépendances épinglées ; `dvc.yaml` décrit les entrées et sorties de chaque étape.
- **Référence de dérive** : l'entraînement exporte les données d'apprentissage (`reference.csv`), qui servent de point de comparaison en production.
- **Journal des entrées** (`INPUT_LOG`) : désactivé par défaut, il alimente la détection de dérive.

## Suite

La surveillance de dérive et le réentraînement automatique sont dans [mlops-drift-platform](https://github.com/Ala012/mlops-drift-platform).
