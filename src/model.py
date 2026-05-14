"""
model.py
Entraînement, évaluation et comparaison des modèles NLP
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, f1_score,
                              accuracy_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split


LABEL_NAMES = ['Négatif', 'Neutre', 'Positif']


def stratified_split(df: pd.DataFrame,
                      text_col: str = 'text_lemma',
                      label_col: str = 'label',
                      test_size: float = 0.2,
                      random_state: int = 42):
    """Split stratifié train/test."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col], df[label_col],
        test_size=test_size,
        random_state=random_state,
        stratify=df[label_col]
    )
    print(f'Train : {len(X_train):,} | Test : {len(X_test):,}')
    return X_train, X_test, y_train, y_test


def train_and_evaluate(model, X_train, X_test, y_train, y_test,
                        model_name: str = 'Modèle') -> dict:
    """Entraîne un modèle et retourne les métriques."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='macro')

    print(f'\n=== {model_name} ===')
    print(f'Accuracy : {acc:.4f} | F1 macro : {f1:.4f}')
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

    return {
        'model': model,
        'model_name': model_name,
        'y_pred': y_pred,
        'accuracy': acc,
        'f1_macro': f1
    }


def plot_comparison(results: dict, save_path: str = None):
    """Graphique de comparaison des modèles."""
    names = list(results.keys())
    accs  = [results[n]['accuracy'] for n in names]
    f1s   = [results[n]['f1_macro'] for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width/2, accs, width, label='Accuracy',  color='#534AB7', alpha=0.85)
    ax.bar(x + width/2, f1s,  width, label='F1 macro',  color='#1D9E75', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(' ', '\n') for n in names], fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_title('Comparaison des modèles NLP')
    ax.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_confusion(y_true, y_pred, model_name: str = '', save_path: str = None):
    """Matrice de confusion."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=LABEL_NAMES,
        ax=ax, colorbar=False, cmap='Purples'
    )
    ax.set_title(f'Matrice de confusion — {model_name}')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def save_model(model, path: str):
    joblib.dump(model, path)
    print(f'Modèle sauvegardé : {path}')


def load_model(path: str):
    return joblib.load(path)


def predict_sentiment(text: str, vectorizer, model, label_map=None) -> str:
    """
    Prédit le sentiment d'un texte brut.
    Utile pour tester le modèle en production.
    """
    from src.text_utils import clean_tweet
    import spacy
    nlp = spacy.load('en_core_web_sm')

    clean = clean_tweet(text)
    doc   = nlp(clean)
    lemma = ' '.join([t.lemma_ for t in doc if not t.is_stop and len(t.lemma_) > 2])

    X = vectorizer.transform([lemma])
    pred = model.predict(X)[0]

    if label_map is None:
        label_map = {0: 'Négatif', 1: 'Neutre', 2: 'Positif'}
    return label_map.get(pred, str(pred))
