# 💊 Application de Gestion des Stocks & Ventes + API Prédictive CatBoost (Python / Flask)

## Contexte & Besoin
La gestion des stocks, des ventes et des médicaments exige une grande précision pour éviter les ruptures, limiter les pertes et anticiper la demande. L’objectif était de centraliser le suivi opérationnel tout en intégrant une dimension prédictive basée sur la donnée.

## Ce que j’ai réalisé
- **Développement de l’application métier** : gestion complète des stocks, suivi des ventes et des mouvements de médicaments (SQLite + Flask + Bootstrap).
- **Modélisation Machine Learning** : entraînement et évaluation d’un modèle **CatBoost** (avec Python et Scikit-learn) adapté aux données tabulaires métier (`MAE: 2.425`, `RMSE: 3.149`, `R²: 0.578`).
- **Mise en production via API REST** : exposition du modèle via une API Flask permettant à l’application d’interroger le modèle en temps réel et d’intégrer les prédictions directement dans le workflow utilisateur.

## Structure du Projet
```text
Projet_Portfolio_2_Pharmacie_CatBoost/
├── app.py                     # Application Flask & API REST
├── database.py                # Schéma SQLite (medicaments, ventes, mouvements_stock)
├── requirements.txt           # Dépendances Python
├── data/
│   ├── generate_data.py       # Génération de données réalistes (365 jours)
│   └── pharmacie.db           # Base SQLite générée
├── ml/
│   ├── train_model.py         # Entraînement & évaluation CatBoost
│   ├── catboost_demand_model.cbm
│   └── model_metrics.json
└── templates/                 # Interface Web (Dashboard, Stocks, Ventes, API Docs)
```

## Installation & Lancement
```bash
pip install -r requirements.txt
python data/generate_data.py
python ml/train_model.py
python app.py
```
L'application est ensuite accessible sur `http://127.0.0.1:5000` (et la documentation API sur `http://127.0.0.1:5000/api/docs`).

## Compétences / Tags
`Python` • `Flask` • `CatBoost` • `Scikit-learn` • `API REST` • `SQL` • `Data Science`
