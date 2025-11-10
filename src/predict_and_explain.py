"""
Predict + LIME explanation script for a single real-world text.
Usage:
  # interactive (recommended)
  python -m src.predict_and_explain

  # one-shot (non-interactive)
  python -m src.predict_and_explain "I feel sad and hopeless today"
"""
import os
import json
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
from lime.lime_text import LimeTextExplainer

MODEL_DIR = "models/distilroberta_finetuned"
OUTPUTS_DIR = "outputs"
os.makedirs(OUTPUTS_DIR, exist_ok=True)

def load_label_map(model_dir):
    lm_path = os.path.join(model_dir, "label_map.json")
    if not os.path.exists(lm_path):
        raise FileNotFoundError(f"label_map.json not found in {model_dir}")
    m = json.load(open(lm_path, "r", encoding="utf-8"))
    labels = m.get("labels", None)
    # support two formats: dict {"0":"Normal",...} or list ["Normal",...]
    if isinstance(labels, dict):
        # convert to list by index order
        labels_list = [labels[str(i)] for i in range(len(labels))]
    elif isinstance(labels, list):
        labels_list = labels
    else:
        raise ValueError("Unsupported label_map format. Expected {labels: {...}} or {labels: [...]}")

    return labels_list

def build_pipeline(model_dir):
    device = 0 if torch.cuda.is_available() else -1
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    # pipeline with top_k=None returns full score vector for each input
    clf = pipeline("text-classification", model=model, tokenizer=tokenizer, top_k=None, device=device)
    return clf

def pipeline_predict_proba(pipeline_fn, texts):
    """
    Given huggingface text-classification pipeline with top_k=None,
    return numpy array shape (n_texts, n_labels) of probabilities.
    """
    outs = pipeline_fn(texts)  # returns list of list-of-dicts
    probs = []
    for out in outs:
        # out is list of dicts [{'label': 'LABEL_0', 'score': 0.9}, ...]
        scores = [d["score"] for d in out]
        probs.append(scores)
    return np.array(probs)

def predict_and_explain(text, clf_pipeline, labels, explain_num_features=8, save_prefix="lime"):
    # predict
    probs = pipeline_predict_proba(clf_pipeline, [text])[0]
    pred_idx = int(np.argmax(probs))
    pred_label = labels[pred_idx]
    print("\n--- Prediction ---")
    print("Text:", text)
    print(f"Predicted label: {pred_label}  (index {pred_idx})")
    # show top-3 scores
    topk = np.argsort(probs)[::-1][:3]
    print("Top scores:")
    for i in topk:
        print(f"  {labels[i]}: {probs[i]:.4f}")

    # LIME explanation
    print("\n--- Generating LIME explanation (this may take a few seconds) ---")
    explainer = LimeTextExplainer(class_names=labels)

    # Lime wants a classifier function that returns probability matrix (n x num_labels)
    def predict_proba_for_lime(texts):
        return pipeline_predict_proba(clf_pipeline, texts)

    exp = explainer.explain_instance(text, predict_proba_for_lime, num_features=explain_num_features)

    # Save PNG figure
    fig = exp.as_pyplot_figure()
    png_path = os.path.join(OUTPUTS_DIR, f"{save_prefix}_explain.png")
    fig.savefig(png_path, bbox_inches="tight")
    try:
        import matplotlib.pyplot as plt
        plt.close(fig)
    except Exception:
        pass

    # Save HTML explanation
    html_path = os.path.join(OUTPUTS_DIR, f"{save_prefix}_explain.html")
    with open(html_path, "w", encoding="utf-8") as hf:
        hf.write(exp.as_html())

    # Also print the features LIME returned
    print(f"LIME explanation saved -> {png_path}")
    print(f"LIME HTML saved -> {html_path}")
    print("\nTop LIME features (word : weight):")
    for feat, weight in exp.as_list():
        print(f"  {feat} : {weight:.4f}")

    return pred_label, probs, png_path, html_path

def main_from_args():
    import sys
    args = sys.argv[1:]
    if len(args) >= 1:
        # treat entire argument string as the text
        text = " ".join(args)
        interactive = False
    else:
        interactive = True

    # load model & labels
    labels = load_label_map(MODEL_DIR)
    clf = build_pipeline(MODEL_DIR)

    if interactive:
        print("Interactive mode — enter text to classify (type 'exit' to quit):")
        while True:
            text = input("\nEnter text: ").strip()
            if text.lower() in ("exit", "quit"):
                break
            if text == "":
                continue
            predict_and_explain(text, clf, labels, explain_num_features=8, save_prefix="lime")
    else:
        pred_label, probs, png, html = predict_and_explain(text, clf, labels, explain_num_features=8, save_prefix="lime")
        print("\nDone.")

if __name__ == "__main__":
    main_from_args()
