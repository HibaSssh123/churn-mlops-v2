# Churn prediction (mini projet MLOps)

Prédire quels clients risquent de quitter l'entreprise (classification supervisée).

> Les données sont **synthétiques** (`src/make_dataset.py`) : 5000 clients, 33 % de churn.

## Lancer le projet

Python 3.12 (les versions figées ne s'installent pas avec 3.13).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.make_dataset   # crée data/raw.csv
python -m src.validate_data  # vérifie le schéma (Pandera)
python -m src.train          # entraîne et sauvegarde le modèle
python -m src.drift          # rapport dans metrics/drift_report.html
pytest
uvicorn app.main:app         # API : http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Après `make_dataset`, `dvc repro` enchaîne validation, entraînement et drift
(le dossier doit être un dépôt Git).

## API et monitoring avec Docker

Entraînez d'abord le modèle (`python -m src.train`), arrêtez tout `uvicorn`
déjà lancé (port 8000), puis :

```bash
docker compose up --build
```

| Service | Adresse |
|---|---|
| API | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana (admin / admin) | http://localhost:3000, tableau « Churn API » |

Envoyez quelques requêtes `/predict` pour voir les courbes. Après un nouvel
entraînement : `docker compose restart api`.

## Les 10 étapes de l'atelier

| Étape | Où |
|---|---|
| 1. DVC + Git | `data/raw.csv.dvc`, `dvc.yaml` |
| 2. Pandera | `src/validate_data.py` |
| 3 à 6. Optuna, MLflow, quality gate, registry | `src/train.py` |
| 7. FastAPI | `app/main.py` |
| 8. Docker Compose | `docker-compose.yml`, `Dockerfile` |
| 9. Prometheus + Grafana | `monitoring/` |
| 10. Evidently | `src/drift.py` |
| CI | `.github/workflows/ci.yml` |

**Quality gate** : le modèle n'est promu que si l'AUC de test est au moins 0,75.
Sinon l'entraînement échoue et le modèle n'est pas promu.

## Structure

| Fichier | Rôle |
|---|---|
| `src/preprocessing.py` | nettoyage, découpage, pipelines |
| `src/train.py` | comparaison, Optuna, suivi MLflow |
| `src/drift.py` | dérive des données (Evidently) |
| `app/main.py` | API FastAPI : `/health`, `/predict`, `/metrics` (Prometheus) |
| `dvc.yaml` | pipeline reproductible |

## Résultats (jeu de test, 1000 clients)

| Mesure | Valeur |
|---|---|
| Modèle retenu | régression logistique |
| ROC AUC (validation croisée) | 0,842 (Random Forest : 0,833) |
| ROC AUC (test) | 0,831 |
| Recall | 0,77 |
| Précision | 0,56 |
| F1 | 0,65 |
| Accuracy | 0,73 (répondre toujours « reste » : 0,67) |

## Questions probables en entretien

**Pourquoi la régression logistique et pas le Random Forest ?**
Elle fait un peu mieux en validation croisée. C'est logique : les données sont
générées avec une formule logistique. Sur de vraies données, le résultat
pourrait être différent.

**Pourquoi un seuil de 0,33 et pas 0,5 ?**
Il maximise le F1 sur le train. Un seuil plus bas détecte plus de clients à
risque (recall), mais avec plus de fausses alertes (précision). En entreprise,
on le choisirait selon le coût d'un client perdu et d'une offre de fidélisation.

**Comment évitez-vous la fuite de données (data leakage) ?**
Le test est séparé au début. L'imputation et la normalisation sont dans le
pipeline, donc apprises sur le train seulement. Le modèle et le seuil sont
choisis sans regarder le test.

**C'est quoi le data drift ?**
Les nouvelles données ne ressemblent plus à celles de l'entraînement. Ici il
est **simulé** (prix +25 %, ancienneté divisée par 2) et Evidently le détecte.

**Les limites ?**
Données synthétiques, quatre variables seulement, pas de vraie production, pas
de déploiement sur un serveur.
