"""
text_utils.py
Fonctions de nettoyage et preprocessing des tweets
"""

import re
import pandas as pd
import nltk
import spacy
from nltk.corpus import stopwords

# Téléchargements NLTK
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

STOP_WORDS = set(stopwords.words('english'))


def clean_tweet(text: str) -> str:
    """
    Nettoyage complet d'un tweet :
    - Minuscules
    - Suppression @mentions, URLs, hashtags (#mot → mot)
    - Suppression caractères spéciaux et chiffres
    - Suppression espaces multiples
    """
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def lemmatize_text(text: str, nlp) -> str:
    """
    Lemmatisation avec spaCy :
    - Retourne la forme de base de chaque mot
    - Supprime les stopwords et mots trop courts
    """
    doc = nlp(text)
    tokens = [
        token.lemma_ for token in doc
        if not token.is_stop
        and not token.is_punct
        and len(token.lemma_) > 2
    ]
    return ' '.join(tokens)


def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = 'text',
                          spacy_model: str = 'en_core_web_sm') -> pd.DataFrame:
    """
    Pipeline complet de preprocessing sur un DataFrame.
    Ajoute les colonnes : text_clean, text_lemma, tweet_length
    """
    nlp = spacy.load(spacy_model)
    df = df.copy()

    print('Nettoyage des tweets...')
    df['text_clean'] = df[text_col].apply(clean_tweet)

    print('Lemmatisation (peut prendre 2-3 min)...')
    df['text_lemma'] = df['text_clean'].apply(lambda t: lemmatize_text(t, nlp))

    df['tweet_length'] = df[text_col].str.len()

    return df


def encode_labels(df: pd.DataFrame,
                  label_col: str = 'airline_sentiment') -> pd.DataFrame:
    """Encode le sentiment en entier : negative=0, neutral=1, positive=2."""
    LABEL_MAP = {'negative': 0, 'neutral': 1, 'positive': 2}
    df = df.copy()
    df['label'] = df[label_col].map(LABEL_MAP)
    return df
