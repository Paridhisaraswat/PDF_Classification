import config
from src.extractor import extract_from_folder
from src.preprocessor import preprocess_df
from src.training import train, save_artifacts
from src.predictor import predict
from src.evaluator import evaluate
from src.exporter import save_csv

def main():
   
   
    train_df = preprocess_df(extract_from_folder(config.TRAIN_DIR))

    
    test_df  = preprocess_df(extract_from_folder(config.TEST_DIR))

    vectorizer, model = train(
        train_df,
        config.TFIDF_MAX_FEATURES
    )
    save_artifacts(vectorizer, model, config.MODEL_PATH)

    # Predict
    
    results = predict(test_df, vectorizer, model)

    #  Evaluate
    print("\n--- Evaluation ---")
    evaluate(results, test_df)

    #  Export
    print("\n--- Saving CSV ---")
    save_csv(results, config.OUTPUT_CSV)

if __name__ == "__main__":
    main()