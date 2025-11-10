# src/evaluate.py
import pandas as pd
import numpy as np
import os
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from src.utils import save_json, ensure_dirs

# === File paths ===
MODEL_DIR = "models/distilroberta_finetuned"
TEST_CSV = "data/test.csv"
OUT_METRICS = "outputs/roberta_metrics.json"
OUT_CM_PNG = "outputs/confusion_matrix.png"


# === Batch-based prediction to prevent memory errors ===
def predict_with_model(texts, model, tokenizer, device, batch_size=16):
    preds, probs = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, return_tensors="pt").to(device)
            outputs = model(**enc)
            logits = outputs.logits
            batch_probs = torch.softmax(logits, dim=-1).cpu().numpy()
            batch_preds = np.argmax(batch_probs, axis=1)
            preds.extend(batch_preds)
            probs.extend(batch_probs)
            print(f"✅ Processed {i + len(batch)} / {len(texts)} samples")
    return np.array(preds), np.array(probs)


# === Main evaluation function ===
def main():
    ensure_dirs()

    # Step 1: Load test data
    if not os.path.exists(TEST_CSV):
        raise FileNotFoundError(f"❌ Test CSV not found at {TEST_CSV}")
    test_df = pd.read_csv(TEST_CSV)

    # Step 2: Check model folder
    if not os.path.exists(MODEL_DIR):
        raise FileNotFoundError("❌ Model directory not found. Run train_roberta.py first.")

    # Step 3: Load label map
    label_map_path = os.path.join(MODEL_DIR, "label_map.json")
    if not os.path.exists(label_map_path):
        raise FileNotFoundError("❌ label_map.json not found. Please recreate it in models/distilroberta_finetuned/")
    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    labels = label_map["labels"]

    # Step 4: Load tokenizer and model
    print("🚀 Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"💻 Using device: {device}")

    # Step 5: Prepare data
    texts = test_df["statement"].astype(str).tolist()
    y_true = test_df["status"].tolist()

    # Step 6: Run predictions
    preds, probs = predict_with_model(texts, model, tokenizer, device)

    # Step 7: Map predictions
    pred_labels = [labels[int(p)] if isinstance(labels, list) else labels[str(p)] for p in preds]


    # Step 8: Calculate metrics
    report = classification_report(y_true, pred_labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, pred_labels).tolist()

    accuracy = accuracy_score(y_true, pred_labels)
    macro_f1 = f1_score(y_true, pred_labels, average="macro")

    # Step 9: Save results
    out = {
        "classification_report": report,
        "confusion_matrix": cm,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }
    save_json(out, OUT_METRICS)

    print("\n🎯 Evaluation Complete!")
    print(f"✅ Accuracy: {accuracy * 100:.2f}%")
    print(f"✅ Macro F1-Score: {macro_f1 * 100:.2f}%")
    print(f"📁 Results saved to: {OUT_METRICS}")


if __name__ == "__main__":
    main()
