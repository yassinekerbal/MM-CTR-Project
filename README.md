# MM-CTR : Prédiction du taux de clic par apprentissage multimodal

## 1. Présentation du projet

Ce projet s'inscrit dans le cadre du challenge **« MM-CTR: The Multimodal CTR Prediction Challenge at WebConf 2025 »**.

L'objectif est de développer des modèles de prédiction du taux de clic (*Click-Through Rate – CTR*) à partir du jeu de données **MicroLens_1M_x2**.

Le principe consiste à exploiter différentes informations relatives aux utilisateurs et aux éléments recommandés (*items*), notamment :
- Les informations textuelles des items.
- Les caractéristiques visuelles des images.
- Les caractéristiques catégorielles.
- L'historique des interactions des utilisateurs.

Deux approches complémentaires sont étudiées : Task 1 et Task 2.

## 2. Graphical Abstract

Le schéma suivant présente le pipeline global du projet MM-CTR, depuis les données multimodales jusqu'à la génération des prédictions CTR.

![Graphical Abstract du projet MM-CTR](graphical_abstract.png)

## 3. Vidéo de présentation du projet

Conformément aux consignes de l'enseignant, une vidéo de présentation de **3 à 6 minutes** accompagne ce projet.

Cette vidéo présente :
- L'approche globale adoptée.
- Les principaux choix de conception et de modélisation.
- Les résultats obtenus lors de l'évaluation.

**Lien de la vidéo :** [Voir la présentation du projet](URL_DE_TA_VIDEO)

## 4. Jeu de données

Les expérimentations utilisent le jeu de données **MicroLens_1M_x2**, composé notamment de :

- `train.parquet` : données d'entraînement.
- `valid.parquet` : données de validation.
- `test_unlabeled.parquet` : données de test sans étiquettes.
- `item_info.parquet` : informations et représentations des items.
- `item_raw_feature.parquet` : caractéristiques textuelles et visuelles brutes.

Le jeu de données original n'est pas inclus dans ce dépôt GitHub.

## 5. Méthodologie et approches développées

### Task 1 – Représentations multimodales, fusion adaptative et DIN

L'objectif de cette première approche est de construire une représentation multimodale de dimension 128 pour chaque item.

Le pipeline comprend les étapes suivantes :

1. Extraction des représentations textuelles à l'aide de BERT.
2. Extraction des représentations visuelles à l'aide de CLIP-ResNet50.
3. Réduction dimensionnelle des représentations à 128 dimensions avec PCA.
4. Comparaison de plusieurs stratégies de fusion : concaténation, fusion à poids fixes et fusion adaptative.
5. Développement d'un mécanisme de fusion adaptative (*Gated Fusion*).
6. Utilisation des représentations multimodales obtenues dans le modèle officiel DIN (*Deep Interest Network*) pour la prédiction du CTR.

Le mécanisme Gated Fusion apprend à pondérer les informations textuelles et visuelles afin de produire une représentation multimodale unifiée.

### Task 2 – Développement d'un modèle CTR personnalisé

La deuxième approche utilise les représentations d'items de 128 dimensions fournies par les organisateurs du challenge.

Un modèle CTR personnalisé est développé avec les composants suivants :

1. Extraction de la représentation de l'item cible.
2. Extraction des représentations des items présents dans l'historique utilisateur.
3. Mécanisme d'attention par produit scalaire entre l'item cible et l'historique.
4. Construction d'un vecteur de contexte représentant les intérêts de l'utilisateur.
5. Intégration des caractéristiques catégorielles `likes_level` et `views_level`.
6. Utilisation d'un réseau de neurones multicouche (MLP) pour produire la probabilité de clic.

Les représentations d'items fournies par les organisateurs restent fixes pendant l'entraînement du modèle.

## 6. Résultats expérimentaux

Les performances sont évaluées à l'aide de l'aire sous la courbe ROC (*AUC – Area Under the ROC Curve*).

Résultats obtenus sur l'ensemble de validation :

| Approche | AUC de validation |
|---|---:|
| Task 1 – Gated Fusion + DIN | 0,73717 |
| Task 2 – Modèle CTR personnalisé | 0,70344 |

Les deux modèles ont également généré des prédictions sur les **343 025 exemples** de l'ensemble de test non étiqueté.

**Remarque :** les valeurs présentées correspondent aux résultats de validation et non aux scores officiels obtenus sur Codabench.

## 7. Structure du projet

```text
MM-CTR-Project/
│
├── graphical_abstract.png
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── MicroLens_1M_x2/
│   └── processed/
│
├── notebooks/
│   ├── 01_exploration_dataset.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_task1_multimodal_embeddings.ipynb
│   ├── 04_task1_gated_fusion.ipynb
│   └── 05_task2_custom_ctr.ipynb
│
├── src/
│   ├── preprocessing/
│   ├── embeddings/
│   ├── fusion/
│   ├── models/
│   └── evaluation/
│
├── official_baseline/
│   ├── config/
│   ├── src/
│   ├── prediction.py
│   └── run_expid.py
│
├── results/
│   ├── task1_din_predictions.csv
│   └── task2/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Les dossiers contenant les données, les résultats expérimentaux et les checkpoints sont exclus du dépôt GitHub afin d'éviter le stockage de fichiers volumineux.

## 8. Technologies utilisées

- **Python** : développement et traitement des données.
- **PyTorch** : conception et entraînement des modèles.
- **NumPy et Pandas** : manipulation des données.
- **Scikit-learn** : réduction dimensionnelle et évaluation.
- **PyArrow** : lecture des fichiers Parquet.
- **FuxiCTR** : utilisation du modèle officiel DIN.
- **Google Colab** : environnement d'expérimentation.
- **Git et GitHub** : gestion et partage du code.

## 9. Reproductibilité des expérimentations

Pour reproduire les expérimentations :

1. Cloner le dépôt GitHub.
2. Installer les dépendances indiquées dans `requirements.txt`.
3. Télécharger le jeu de données MicroLens_1M_x2 conformément aux instructions officielles du challenge.
4. Configurer les chemins d'accès aux données.
5. Exécuter les notebooks dans l'ordre numérique.
6. Générer les représentations multimodales et entraîner les modèles.
7. Produire les prédictions finales sur l'ensemble de test.

Les expérimentations ont été réalisées principalement avec Google Colab.

## 10. Auteur

**Yassine Kerbal**

Étudiant en Master Web Intelligence et Sciences des Données (WISD).

**Projet académique :** MM-CTR – Multimodal CTR Prediction Challenge.
