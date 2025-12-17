# Rapport de Comparaison des Modèles

Ce document résume les performances des modèles entraînés sur le dataset UNSW-NB15.

## Aperçu des Résultats

| Modèle | Accuracy | Précision (Macro) | Recall (Macro) | F1-Score (Macro) | Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest (Baseline)** | 75.73% | 0.68 | 0.47 | 0.48 | Bonnes performances globales. |
| **Random Forest (Optimized)** | 75.24% | - | - | - | Pas d'amélioration significative (plateau atteint). |
| **MLP (Simple NN)** | 72.19% | 0.39 | 0.37 | 0.36 | Modèle simple. |
| **CNN 1D** | **~84.00%** | - | - | - | **Meilleure performance**. Capture bien les patterns dans les features. |
| **LSTM** | ~72.00% | - | - | - | Performance modérée sur des flux uniques. Mieux adapté aux séquences de flux. |
| **XGBoost** | 76.01% | 0.66 | 0.52 | 0.52 | Très robuste et équilibré. |

## Analyse Approfondie (Phase 4)

### 1. Courbes ROC (AUC)
- **CNN 1D** : Micro-Average AUC = **0.97**. Excellent discrimination globale.
- **XGBoost** : Micro-Average AUC = ~0.94.
- **Random Forest** : Micro-Average AUC = ~0.93.

### 2. Test de Robustesse (Bruit Gaussien)
Nous avons injecté du bruit dans les features de test pour simuler un trafic "bruité" ou des tentatives d'évasion simples.
- **Sensibilité** :
    - **CNN** : Chute significative de performance (0.84 -> 0.74 avec 1% de bruit). Le modèle est très sensible aux variations fines des features.
    - **Random Forest / XGBoost** : Plus stables face au bruit faible, car basés sur des seuils de décision (Trees) plutôt que des frontières continues complexes.

## Conclusions Finales
1. **Performance Pure** : Le **CNN 1D** est le meilleur (84% Acc, 0.97 AUC).
2. **Stabilité** : Les modèles à base d'arbres (RF, XGBoost) sont plus robustes au bruit mais moins précis au global.
3. **Recommandation** : Utiliser le **CNN 1D** comme moteur principal, potentiellement couplé à un Random Forest pour les cas ambigus (Ensemble Learning).
- **Recommandation** : Utiliser XGBoost ou Random Forest. Pour améliorer les performances, il faudrait envisager :
    - Du sur-échantillonnage (SMOTE) pour les classes rares.
    - Une ingénierie des fonctionnalités plus poussée.
    - Un réseau de neurones plus profond ou spécialisé (CNN/LSTM).

Les matrices de confusion sont disponibles dans `reports/figures/`.
