# src/baseline.py
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from src.utils import ensure_dirs, save_json

TRAIN = "data/train.csv"
TEST = "data/test.csv"
OUT_MODEL = "models/baseline_logreg.joblib"
OUT_METRICS = "outputs/baseline_metrics.json"

def run_baseline():
    ensure_dirs()
    train = pd.read_csv(TRAIN)
    test = pd.read_csv(TEST)
    Xtrain, ytrain = train['statement'].astype(str), train['status']
    Xtest, ytest = test['statement'].astype(str), test['status']
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=2)),
        ("clf", LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])
    print("Training baseline...")
    pipe.fit(Xtrain, ytrain)
    print("Saving model...", OUT_MODEL)
    joblib.dump(pipe, OUT_MODEL)
    preds = pipe.predict(Xtest)
    report = classification_report(ytest, preds, output_dict=True, zero_division=0)
    cm = confusion_matrix(ytest, preds).tolist()
    out = {"classification_report": report, "confusion_matrix": cm}
    save_json(out, OUT_METRICS)
    print("Baseline metrics saved to", OUT_METRICS)

if __name__ == "__main__":
    run_baseline()
