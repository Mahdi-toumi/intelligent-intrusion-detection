# Rapport Technique Final - Système de Détection d'Intrusions Intelligent (IDS)

## 1. Introduction et Contexte
Ce projet vise à concevoir un IDS intelligent capable de détecter les intrusions réseaux en utilisant des techniques de Machine Learning (ML) et Deep Learning (DL). L'objectif est de surpasser les limites des systèmes basés sur des règles (comme Snort) en identifiant des motifs complexes et des anomalies.

## 2. Méthodologie

### 2.1 Dataset
- **Choix** : UNSW-NB15.
- **Justification** : Plus récent et complexe que KDD99/NSL-KDD, il reflète mieux le trafic moderne et contient 9 familles d'attaques.
- **Préparation** :
    - Nettoyage : Suppression des IDs.
    - Encodage : LabelEncoding pour les variables catégorielles (`proto`, `service`, `state`).
    - Normalisation : MinMaxScaler pour les variables numériques.

### 2.2 Modèles Évalués
Nous avons implémenté et comparé 4 architectures :
1.  **Random Forest (Baseline)** : Algorithme d'ensemble robuste, interprétable.
2.  **XGBoost (Boosting)** : Très performant sur données tabulaires, gère bien le déséquilibre.
3.  **MLP (Deep Learning Simple)** : Réseau de neurones dense classique.
4.  **CNN 1D (Deep Learning Avancé)** : Réseau convolutif pour capturer les corrélations locales dans les features.
5.  **LSTM (Séquentiel)** : Réseau récurrent (testé, mais moins performant sur ce format de données non-temporel par paquet).

## 3. Résultats et Comparaison

| Modèle | Accuracy Global | AUC Micro-AVG | Robustesse (Bruit) |
| :--- | :--- | :--- | :--- |
| **Random Forest** | ~75.7% | 0.93 | Moyenne |
| **XGBoost** | ~76.0% | 0.94 | Moyenne |
| **CNN 1D** | **~84.0%** | **0.97** | Faible (Sensible) |
| **MLP** | ~72.2% | - | Faible |

**Analyses Clés** :
- Le **CNN 1D** est le plus performant en capacité de détection pure.
- **XGBoost** offre le meilleur compromis Performance/Stabilité/Vitesse pour un déploiement temps réel.
- Les classes rares (`Analysis`, `Backdoor`) restent difficiles à détecter sans techniques d'augmentation de données (SMOTE).

## 4. Module IDS et Visualisation
Une interface a été développée avec **Streamlit** (`src/app/app.py`) pour :
- Simuler un flux de trafic continu.
- Appliquer le modèle de détection en temps réel.
- Visualiser les métriques de sécurité (KPIs, Graphiques).
- Générer des alertes instantanées.

## 5. Instructions de Déploiement
1.  **Prérequis** : Python 3.8+, pip.
2.  **Installation** : `pip install -r requirements.txt`.
3.  **Lancement** : `streamlit run src/app/app.py`.
4.  **Docker (Optionnel)** : Un `Dockerfile` peut être ajouté pour conteneuriser l'application.

## 6. Perspectives
- **Amélioration des données** : Utiliser SMOTE ou GANs pour générer plus d'exemples d'attaques rares.
- **Modèle Hybride** : Combiner CNN (extraction de features) et LSTM (séquence temporelle) sur des flux TCP complets.
- **Intégration SIEM** : Connecter les alertes (JSON/Syslog) vers une stack ELK.
