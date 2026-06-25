from sklearn.metrics import classification_report, accuracy_score

def evaluate(results_df, test_df):
    merged  = results_df.copy()
    merged["True Label"] = test_df["category"].values

    y_true = merged["True Label"]
    y_pred = merged["PDF Category"]

    acc = accuracy_score(y_true, y_pred)
    print(f"\n[evaluator] Accuracy: {acc * 100:.1f}%\n")
    print(classification_report(y_true, y_pred))