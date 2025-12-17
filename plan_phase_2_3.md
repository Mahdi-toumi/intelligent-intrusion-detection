# Plan de Mise en Œuvre - Phase 2 (Suite) & Phase 3

## Objectif
Préparer les données pour le Machine Learning et concevoir les premiers modèles de détection d'intrusion.

## Étapes à venir

### 1. Nettoyage et Préparation des Données (Data Cleaning)
- **Fichiers cibles** : `data/raw/UNSW_NB15_*.csv`
- **Actions** :
    - Gestion des valeurs manquantes (s'il y en a).
    - Encodage des variables catégorielles (ex: `proto`, `service`, `state`) via LabelEncoding ou OneHotEncoding.
    - Normalisation des valeurs numériques (MinMax ou Standard Scaler) pour aider les algorithmes comme SVM ou Neural Networks.
- **Livrable** : Script `src/features/build_features.py` et données dans `data/processed/`.

### 2. Conception du Modèle (Model Design)
- **Approche** : Tester plusieurs algorithmes.
    - **Baseline** : Random Forest (robuste, pas besoin de beaucoup de scaling).
    - **Avancé** : Deep Learning (MLP ou petit CNN 1D).
- **Entraînement** :
    - Séparation Train/Validation.
    - Évaluation sur le Test set officiel.
- **Livrable** : Script `src/models/train_model.py`.

### 3. Évaluation Initiale
- Calcul des métriques : Accuracy, Precision, Recall, F1-Score.
- Matrice de confusion pour voir les faux positifs/négatifs.

## Fichiers à créer
- `src/features/preprocess.py` : Pour le pipeline de transformation.
- `notebooks/02_preprocessing_and_baseline.ipynb` : Pour prototyper le nettoyage et un premier modèle.
