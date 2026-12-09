# MM-CTR : Prédiction du taux de clic par apprentissage multimodal

## 1. Présentation du projet

Ce projet s'inscrit dans le cadre du challenge **« MM-CTR: The Multimodal CTR Prediction Challenge at WebConf 2025 »**, réalisé dans le cadre du module **Web Mining & LLMs**.

L'objectif est de développer des modèles de prédiction du taux de clic (*Click-Through Rate – CTR*) à partir du jeu de données **MicroLens_1M_x2**.

Le principe consiste à exploiter différentes informations relatives aux utilisateurs et aux éléments recommandés (*items*), notamment :

- Les informations textuelles des items.
- Les caractéristiques visuelles des images.
- Les caractéristiques catégorielles.
- L'historique des interactions des utilisateurs.

Deux approches complémentaires sont étudiées : **Task 1** et **Task 2**, dans le cadre d'une approche combinée.

## 2. Graphical Abstract

Le schéma suivant présente le pipeline global du projet MM-CTR, depuis l'extraction des caractéristiques multimodales jusqu'à la génération des prédictions CTR.

![Graphical Abstract du projet MM-CTR](graphical_abstract.png)

## 3. Vidéo de présentation du projet

Conformément aux consignes de l'enseignant, une vidéo de présentation de **3 à 6 minutes** accompagne ce projet.

Cette vidéo présente :

- L'approche globale adoptée.
- Les principaux choix de conception et de modélisation.
- Les architectures développées pour les deux tâches.
- Les résultats obtenus lors de l'évaluation.

**Lien de la vidéo :** [Voir la présentation du projet](https://drive.google.com/file/d/1QpppSHyweZaXXwhebBH3bEBM6edxMkfz/view?usp=sharing)

## 4. Jeu de données

Les expérimentations utilisent le jeu de données **MicroLens_1M_x2**, composé notamment de :

- `train.parquet` : données d'entraînement.
- `valid.parquet` : données de validation.
- `test_unlabeled.parquet` : données de test sans étiquettes.
- `item_info.parquet` : informations et représentations des items.
- `item_raw_feature.parquet` : caractéristiques textuelles et visuelles brutes.

Le jeu de données original n'est pas inclus dans ce dépôt GitHub en raison de sa taille et des conditions de distribution.

## 5. Méthodologie et approches développées

### Task 1 – Représentations multimodales, fusion adaptative et DIN

L'objectif de cette première approche est de construire une représentation multimodale de dimension **128** pour chaque item.

Le pipeline comprend les étapes suivantes :

1. Extraction des représentations textuelles à l'aide de BERT.
2. Extraction des représentations visuelles à l'aide de CLIP-ResNet50.
3. Réduction dimensionnelle des représentations à 128 dimensions avec PCA.
4. Comparaison de plusieurs stratégies de fusion : concaténation, fusion à poids fixes et fusion adaptative.
5. Développement d'un mécanisme de fusion adaptative (*Gated Fusion*).
6. Utilisation des représentations multimodales obtenues dans le modèle officiel DIN (*Deep Interest Network*) pour la prédiction du CTR.

Le mécanisme Gated Fusion apprend à pondérer les informations textuelles et visuelles afin de produire une représentation multimodale unifiée de 128 dimensions.

### Task 2 – Développement d'un modèle CTR personnalisé

La deuxième approche utilise les représentations multimodales de **128 dimensions générées dans la Task 1** à l'aide du mécanisme Gated Fusion.

Un modèle CTR personnalisé est développé avec les composants suivants :

1. Extraction de la représentation de l'item cible.
2. Extraction des représentations des 50 items présents dans l'historique utilisateur.
3. Mécanisme d'attention par produit scalaire entre l'item cible et les items de l'historique.
4. Construction d'un vecteur de contexte représentant les intérêts de l'utilisateur.
5. Intégration des caractéristiques catégorielles `likes_level` et `views_level`.
6. Utilisation d'un réseau de neurones multicouche (MLP) pour produire la probabilité de clic.

Les représentations multimodales générées dans la Task 1 sont conservées figées pendant l'entraînement du modèle CTR personnalisé. Les autres paramètres du modèle sont entraînés afin d'apprendre à prédire le taux de clic.

Les deux tâches sont réalisées séparément, dans une approche en cascade : les représentations produites par la Task 1 sont utilisées comme entrées du modèle de la Task 2.

## 6. Résultats expérimentaux

Les performances sont évaluées à l'aide de l'aire sous la courbe ROC (*AUC – Area Under the ROC Curve*).

Résultats obtenus sur l'ensemble de validation :

| Approche | AUC de validation |
|---|---:|
| Task 1 – Gated Fusion + DIN | **0,73717** |
| Task 2 – Modèle CTR personnalisé | **0,70088** |

Les deux modèles ont également généré des prédictions sur les **343 025 exemples** de l'ensemble de test non étiqueté.

Le fichier final de soumission est disponible dans `results/prediction.zip`. Il contient les prédictions combinées des deux tâches.

**Remarque :** les valeurs présentées correspondent aux résultats obtenus sur l'ensemble de validation et non aux scores officiels de la compétition sur Codabench.

## 7. Structure du projet

```text
MM-CTR-Project/
│
├── graphical_abstract.png
│
├── configs/
│   └── config.yaml
│
├── notebooks/
│   ├── 01_exploration_dataset.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_task1_multimodal_embeddings.ipynb
│   ├── 04_task1_gated_fusion.ipynb
│   └── 05_task2_custom_ctr.ipynb
│
├── official_baseline/
│   ├── config/
│   ├── src/
│   ├── prediction.py
│   └── run_expid.py
│
├── results/
│   └── prediction.zip
│
├── requirements.txt
├── README.md
└── .gitignore
```

Les données brutes, les représentations générées et les checkpoints volumineux sont exclus du dépôt GitHub afin d'éviter le stockage de fichiers trop volumineux.

Le fichier final `results/prediction.zip` est conservé dans le dépôt afin de faciliter l'accès à la soumission.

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

Les fichiers de données et les représentations intermédiaires doivent être générés localement avant l'exécution complète des notebooks.

## 10. Auteur

**Yassine Kerbal**

Étudiant en Master Web Intelligence et Sciences des Données (WISD).

**Projet académique :** MM-CTR – Multimodal CTR Prediction Challenge.

**Module :** Web Mining & LLMs.
