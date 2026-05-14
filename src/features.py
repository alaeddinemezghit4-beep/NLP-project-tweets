"""
features.py
Vectorisation TF-IDF et analyse des features textuelles
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib


def build_tfidf(X_train, max_features: int = 5000,
                ngram_range: tuple = (1, 2),
                min_df: int = 3) -> tuple:
    """
    Entraîne un vectoriseur TF-IDF sur le corpus d'entraînement.
    Retourne (vectoriseur, X_train_tfidf)
    """
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
        strip_accents='unicode'
    )
    X_train_tfidf = tfidf.fit_transform(X_train)
    print(f'Matrice TF-IDF : {X_train_tfidf.shape}')
    print(f'Vocabulaire : {len(tfidf.vocabulary_):,} termes')
    return tfidf, X_train_tfidf


def plot_top_tfidf_terms(tfidf, X_tfidf, top_n: int = 20, save_path: str = None):
    """Affiche les termes avec le score TF-IDF moyen le plus élevé."""
    feature_names = tfidf.get_feature_names_out()
    mean_scores   = X_tfidf.mean(axis=0).A1
    top_idx       = mean_scores.argsort()[-top_n:][::-1]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.barh(
        feature_names[top_idx][::-1],
        mean_scores[top_idx][::-1],
        color='#534AB7'
    )
    ax.set_title(f'Top {top_n} termes TF-IDF (score moyen)')
    ax.set_xlabel('Score TF-IDF moyen')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_discriminant_terms(tfidf, model, label_names: list,
                             top_n: int = 10, save_path: str = None):
    """
    Affiche les termes les plus discriminants par classe
    en utilisant les coefficients d'un modèle linéaire (LogReg, SVM).
    """
    feature_names = tfidf.get_feature_names_out()
    colors = ['#E24B4A', '#888780', '#1D9E75']

    fig, axes = plt.subplots(1, len(label_names), figsize=(6 * len(label_names), 5))

    for i, (label, color) in enumerate(zip(label_names, colors)):
        coefs   = model.coef_[i] if hasattr(model, 'coef_') else np.zeros(len(feature_names))
        top_idx = coefs.argsort()[-top_n:][::-1]
        axes[i].barh(
            [feature_names[j] for j in top_idx][::-1],
            coefs[top_idx][::-1],
            color=color
        )
        axes[i].set_title(f'Top termes — {label}')
        axes[i].set_xlabel('Coefficient')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def save_vectorizer(tfidf, path: str):
    joblib.dump(tfidf, path)
    print(f'Vectoriseur sauvegardé : {path}')


def load_vectorizer(path: str):
    return joblib.load(path)
