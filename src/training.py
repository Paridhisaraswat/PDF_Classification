import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def train(train_df, max_features: int):
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X          = vectorizer.fit_transform(train_df["cleaned"])
    y          = train_df["category"]

    
    model = LogisticRegression()
  
    model.fit(X, y)
    print(f"[trainer] Trained on {len(train_df)} docs")
    print(f"[trainer] Classes: {list(model.classes_)}")
    return vectorizer, model

def save_artifacts(vectorizer, model, path: str):
    with open(path, "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "model": model}, f)
    print(f"[trainer] Model saved → {path}")

def load_artifacts(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["vectorizer"], obj["model"]