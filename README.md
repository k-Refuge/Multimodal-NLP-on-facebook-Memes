# Hateful Meme Detection — Multimodal Classification

Détection de mèmes haineux à partir du [Facebook Hateful Meme Dataset](https://www.kaggle.com/datasets/parthplc/facebook-hateful-meme-dataset) (~9 000 exemples multimodaux) en combinant **texte** et **image**.

## Objectif

Classifier les mèmes comme **haineux (1)** ou **non-haineux (0)** en explorant différentes représentations (embeddings) pour le texte et l'image, puis en testant plusieurs stratégies de fusion multimodale.

## Structure du projet

```
├── HatefulMemeNLP.ipynb   #notebook principal
├── main.py
├── pyproject.toml
└── README.md
```

## Pipeline (HatefulMemeNLP.ipynb)

### 1. Chargement des données
- Téléchargement via `kagglehub`
- Fusion de `train.jsonl` + `dev.jsonl`
- Split train/test (80/20) + équilibrage par sous-échantillonnage

### 2. Traitement du texte
- Nettoyage (minuscules, suppression caractères spéciaux)
- Stemming (SnowballStemmer)
- Lemmatisation (WordNetLemmatizer)

### 3. Traitement des images
- Vérification d'intégrité (images manquantes/corrompues)
- Statistiques de résolution et taille

### 4. Embeddings

**Texte :**

| Méthode | Dim | Description |
|---------|-----|-------------|
| TF-IDF | ~8000 | Pondération terme-fréquence / fréquence inverse |
| Word2Vec | 128 | Vecteurs denses, moyenne par document |
| GloVe | 50 | Pré-entraîné (Wikipedia), moyenne par document |
| Sentence-BERT | 768 | `all-mpnet-base-v2`, embeddings de phrase contextuels |

**Image :**

| Modèle | Dim | Description |
|--------|-----|-------------|
| ResNet18 | 512 | CNN, features avant la couche FC |
| VGG16 | 512 | CNN, average pooling sur les feature maps |
| ViT | 768 | Vision Transformer, token [CLS] |
| CLIP | 512 | OpenAI, projection visuelle |

### 5. Fusion multimodale (CLIP + Sentence-BERT)

| Méthode | Description |
|---------|-------------|
| Concaténation pondérée (α) | Recherche de α par CV stratifiée |
| Concaténation + PCA | Réduction de dimension post-concaténation |
| Late fusion — Moyenne des probabilités | Moyenne pondérée des probas de deux classifieurs |
| Late fusion — Stacking | Méta-classifieur sur les probas des deux modèles |
| Produit de Hadamard | Produit élément par élément après projection PCA |

### 6. Classification finale

Benchmark avec optimisation des hyperparamètres (`GridSearchCV`) sur :
- Logistic Regression
- LinearSVC
- MLP
- Random Forest
- HistGradientBoosting

Évaluation : **F1-score**, accuracy, matrice de confusion, t-SNE.

### Résultats — Fusion CLIP + Sentence-BERT (Concat + PCA)

| Classifieur | Accuracy | F1-score |
|---|---|---|
| **LogisticRegression** 🏆 | **0.7005** | **0.6947** |
| LinearSVC | 0.6986 | 0.6922 |
| HistGradientBoosting | 0.6863 | 0.6875 |
| RandomForest | 0.6900 | 0.6846 |
| MLP | 0.6734 | 0.6654 |

> Meilleur modèle : **LogisticRegression** avec un F1-score de **0.6947** (hyperparamètre optimisé via GridSearchCV : `C=0.01`).

## Installation

```bash
# Python >= 3.12 requis
pip install -e .
```

Ou avec `uv` :

```bash
uv sync
```

## Utilisation

1. Ouvrir `HatefulMemePipeline.ipynb` dans VS Code / Jupyter
2. Exécuter les cellules dans l'ordre
3. Ajuster `N_ROWS` pour un test rapide (ex: `1000`) ou `None` pour toutes les données

## Dépendances principales

- `torch` / `torchvision` — PyTorch, modèles CNN et ViT
- `transformers` — CLIP, ViT (HuggingFace)
- `sentence-transformers` — Sentence-BERT
- `gensim` — Word2Vec, GloVe
- `scikit-learn` — Classifieurs, métriques, preprocessing
- `kagglehub` — Téléchargement du dataset