import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet",   quiet=True)

_stop  = set(stopwords.words("english"))
_lemma = WordNetLemmatizer()

def clean_text(text: str) -> str:
    text   = text.lower()
    text   = re.sub(r"[^a-z\s]", " ", text)
    text   = re.sub(r"\s+", " ", text).strip()
    tokens = [_lemma.lemmatize(w) for w in text.split() if w not in _stop]
    return " ".join(tokens)

def preprocess_df(df: pd.DataFrame) -> pd.DataFrame:
    df          = df.copy()
    df["cleaned"] = df["text"].apply(clean_text)
    return df