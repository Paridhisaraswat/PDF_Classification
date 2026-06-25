import pandas as pd

def predict(test_df, vectorizer, model) -> pd.DataFrame:
    X      = vectorizer.transform(test_df["cleaned"])
    labels = model.predict(X)
    probs  = model.predict_proba(X).max(axis=1)

    return pd.DataFrame({
        "PDF Name":         test_df["filename"].values,
        "PDF Category":     labels,
        "Confidence Score": [f"{p * 100:.1f}%" for p in probs],
    })