# src/explainability.py
"""
Explainability script:
- Loads baseline pipeline and transformer model
- Demonstrates LIME for baseline and SHAP for transformer (approximate)
Saves explanation images to outputs/.
"""
import os
import joblib
import json
import numpy as np
import matplotlib.pyplot as plt
from src.utils import ensure_dirs
from lime.lime_text import LimeTextExplainer
import shap
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
import pandas as pd

BASELINE_MODEL = "models/baseline_logreg.joblib"
TF_MODEL_DIR = "models/distilroberta_finetuned"
TEST_CSV = "data/test.csv"
ensure_dirs()

def lime_explain():
    if not os.path.exists(BASELINE_MODEL):
        print("Baseline model not found; run baseline first.")
        return
    pipe = joblib.load(BASELINE_MODEL)
    test = pd.read_csv(TEST_CSV)
    explainer = LimeTextExplainer(class_names=list(pipe.classes_))
    sample = test['statement'].astype(str).iloc[:5].tolist()
    for i,txt in enumerate(sample):
        exp = explainer.explain_instance(txt, pipe.predict_proba, num_features=6)
        fig = exp.as_pyplot_figure()
        fig.savefig(f"outputs/lime_explain_{i}.png")
        plt.close(fig)
    print("LIME explanations saved to outputs/")

def shap_explain():
    if not os.path.exists(TF_MODEL_DIR):
        print("Transformer model not found; run train_roberta.py first.")
        return
    tokenizer = AutoTokenizer.from_pretrained(TF_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(TF_MODEL_DIR)
    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True, device=device)
    test = pd.read_csv(TEST_CSV)
    sample_texts = test['statement'].astype(str).iloc[:50].tolist()
    # Create a wrapper function for shap that returns probability arrays
    def f(texts):
        outs = classifier(texts)
        # outs: list of list of dict {label:..., score:...}
        probs = []
        for o in outs:
            probs.append([x['score'] for x in o])
        return np.array(probs)
    # Use shap KernelExplainer on a tiny background subset (slow)
    try:
        masker = shap.maskers.Text(tokenizer)
        explainer = shap.Explainer(f, masker=masker, output_names=None)
        shap_values = explainer(sample_texts[:10])
        # save textual plot for the first sample
        shap.plots.text(shap_values[0], display=True)
        plt.savefig("outputs/shap_text_0.png", bbox_inches='tight')
        plt.close()
        print("SHAP explanations saved to outputs/")
    except Exception as e:
        print("SHAP explanation failed (may be resource heavy):", e)

if __name__ == "__main__":
    lime_explain()
    shap_explain()
