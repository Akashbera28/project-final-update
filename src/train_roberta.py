# src/train_roberta.py
"""
Simple Hugging Face Trainer script to fine-tune distilroberta-base (or roberta-base)
Usage:
    python src/train_roberta.py           # normal run
    python src/train_roberta.py --quick   # small epochs, smaller dataset for smoke test
"""
import argparse
import os
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import torch
from sklearn.preprocessing import LabelEncoder
from src.utils import ensure_dirs, save_json

MODEL_NAME = "distilroberta-base"  # change to "roberta-base" if you prefer
OUT_DIR = "models/distilroberta_finetuned"
TRAIN_CSV = "data/train.csv"
VAL_CSV = "data/val.csv"
TEST_CSV = "data/test.csv"
SEED = 42

def compute_class_weights(labels):
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    # return dict label->weight
    return {c: w for c, w in zip(classes, weights)}

def preprocess_dataset(df, tokenizer, max_length=128):
    texts = df['statement'].astype(str).tolist()
    enc = tokenizer(texts, truncation=True, padding='max_length', max_length=max_length)
    return enc

def main(quick=False):
    ensure_dirs()
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    le = LabelEncoder()
    train_df['label'] = le.fit_transform(train_df['status'])
    val_df['label'] = le.transform(val_df['status'])
    labels = list(le.classes_)
    print("Labels:", labels)
    # small quick run uses subset
    if quick:
        train_df = train_df.sample(n=min(2000, len(train_df)), random_state=SEED)
        val_df = val_df.sample(n=min(500, len(val_df)), random_state=SEED)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df)
    def tokenize_fn(ex):
        return tokenizer(ex['statement'], truncation=True, padding='max_length', max_length=128)
    train_ds = train_ds.map(tokenize_fn, batched=True)
    val_ds = val_ds.map(tokenize_fn, batched=True)
    # set format
    train_ds.set_format(type='torch', columns=['input_ids','attention_mask','label'])
    val_ds.set_format(type='torch', columns=['input_ids','attention_mask','label'])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels))
    # compute class weights and pass to Trainer by creating a custom compute_loss
    class_weights = compute_class_weights(train_df['label'].values)
    # convert to tensor
    weights = torch.tensor([class_weights[i] for i in range(len(labels))], dtype=torch.float)
    # create trainer
    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=8 if torch.cuda.is_available() else 16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        num_train_epochs=3 if not quick else 1,
        eval_strategy="epoch",

        save_strategy="epoch",
        seed=SEED,
        load_best_model_at_end=True,
        logging_steps=50
    )

    # custom Trainer to incorporate class weights into loss
    import torch.nn as nn
    from transformers import Trainer

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):

            labels = inputs.get("labels")
            outputs = model(input_ids=inputs.get("input_ids"), attention_mask=inputs.get("attention_mask"))
            logits = outputs.get("logits")
            loss_fct = nn.CrossEntropyLoss(weight=weights.to(logits.device))
            loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    # Save label mapping
    save_json({"labels": labels}, os.path.join(OUT_DIR, "label_map.json"))
    print("Model saved to", OUT_DIR)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="run a quick smoke test on small subsample")
    args = p.parse_args()
    main(quick=args.quick)
