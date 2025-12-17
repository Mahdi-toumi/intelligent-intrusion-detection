# Résumé d'Avancement - Phase 1 & 2 (Initialisation)

## Ce qui a été fait

### 1. Initialisation du Projet
- **Structure du projet** : Création de l'arborescence standard (`data/`, `src/`, `notebooks/`, `models/`).
- **Environnement** : Définition des dépendances dans `requirements.txt` (pandas, scikit-learn, etc.).
- **Documentation** : Création du `README.md` et de la `task.md` pour le suivi.

### 2. Acquisition des Données
- **Dataset retenu** : **UNSW-NB15** (populaire pour les IDS récents).
- **Script de téléchargement** : Développement de `src/data/download_dataset.py` qui récupère automatiquement les fichiers CSV (Training et Testing set) depuis un miroir fiable.
- **Vérification** : Les données sont stockées dans `data/raw/`.

### 3. Exploration Initiale
- **Notebook** : Création de `notebooks/01_initial_exploration.ipynb`.
- **Validation** : Le notebook permet de charger les données et de visualiser la distribution des classes (Normal vs Attack) et des catégories d'attaques.

---
**État actuel** : Le projet est prêt pour le traitement des données (nettoyage, transformation) et la modélisation.
