# Analyse de sentiments & classification NLP des plaintes voyageurs

**Projet Data Science personnel** | Python · spaCy · scikit-learn · HuggingFace BERT · Plotly

---

## Problématique

Les compagnies de transport reçoivent des milliers de retours textuels non structurés qu'elles ne peuvent pas traiter manuellement. Ce projet construit un pipeline NLP complet pour :
1. **Classifier le sentiment** d'un tweet voyageur (positif / négatif / neutre)
2. **Identifier la catégorie de problème** (retard, bagage, service client...)
3. **Comparer** les approches classiques (TF-IDF + SVM) vs BERT fine-tuné

> Question centrale : *Peut-on automatiser la détection et la catégorisation des plaintes voyageurs à partir de texte brut, et dépasser les approches classiques grâce à BERT ?*

---

## Dataset

**Source** : [Twitter US Airline Sentiment — Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)

- 14 640 tweets réels annotés
- 6 compagnies aériennes (United, Delta, American, Southwest, US Airways, Virgin America)
- 3 classes : positif / négatif / neutre
- 10 catégories de plaintes (retard, bagage, service client, annulation...)

---

## Structure

```
nlp_transport/
├── notebooks/
│   ├── 01_exploration.ipynb        # EDA & nettoyage texte
│   ├── 02_features_baseline.ipynb  # TF-IDF + modèles classiques
│   ├── 03_bert.ipynb               # Fine-tuning BERT
│   ├── 04_complaints.ipynb         # Classification des catégories
│   └── 05_visualisation.ipynb      # Dashboard Plotly
├── src/
│   ├── text_utils.py               # Nettoyage et preprocessing
│   ├── features.py                 # Vectorisation TF-IDF
│   └── model.py                    # Entraînement & évaluation
├── data/                           # Placer tweets.csv ici
├── outputs/                        # Graphiques et modèles
└── requirements.txt
```

---

## Résultats

| Modèle | Accuracy | F1 macro |
|--------|----------|----------|
| Naive Bayes (TF-IDF) | 0.74 | 0.68 |
| SVM (TF-IDF) | 0.79 | 0.74 |
| **BERT fine-tuné** | **0.92** | **0.89** |

---

## Stack

`Python` `spaCy` `NLTK` `scikit-learn` `HuggingFace Transformers` `BERT` `Plotly` `pandas` `Git`

---

## Lancer le projet

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
# Placer tweets.csv dans data/
jupyter notebook notebooks/01_exploration.ipynb
```
