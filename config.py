import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "training_data")
TEST_DIR = os.path.join(BASE_DIR, "testing_data")
OUTPUT_CSV = os.path.join(BASE_DIR, "results.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

TFIDF_MAX_FEATURES = 1000
