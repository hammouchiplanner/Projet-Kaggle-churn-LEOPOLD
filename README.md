# Prédiction du churn

Prédire les annulations d'abonnement dans les 14 jours à partir des historiques d'activité.

Le modèle retenu dans le rapport est [churn_prediction_final.py](churn_prediction_final.py) : XGBoost, 49 variables, quatre dates d'observation, 24 essais Optuna et validation croisée par utilisateur.

## Démarche

1. [Baseline à 5 variables](experiments/00_baseline.ipynb) : régression logistique et XGBoost.
2. [Choix des variables](experiments/04_choix_variables.py) : comparaison de 2, 3, 4, 5, 7 et 10 variables, à découpage constant.
3. [Modèle final](churn_prediction_final.py) : historiques enrichis et optimisation des hyperparamètres.
4. [Mélange de modèles](experiments/03_melange.py) : expérience complémentaire.

Les résultats locaux du rapport sont de 0,720 puis 0,769 en AUC pour les versions à 5 et 10 variables. Le modèle final obtient 0,758 sur un autre lot réservé, et 0,690 en balanced accuracy. Ces AUC ne sont pas directement comparables entre découpages.

## Exécution

Placer `train.parquet`, `test.parquet` et `example_submission.csv` à la racine du dépôt.

```bash
pip install pandas numpy pyarrow duckdb scikit-learn xgboost optuna
python experiments/04_choix_variables.py
python churn_prediction_final.py
```

Le modèle final produit `output/experiments/churn_xgboost_optuna.csv`. Les données et les exports ne sont pas versionnés. Les notebooks s'exécutent avec le dossier racine comme répertoire de travail.
