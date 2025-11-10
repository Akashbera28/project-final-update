# src/data_prep.py
import pandas as pd
import os, re
from sklearn.model_selection import train_test_split
from src.utils import ensure_dirs

DATASET = "dataset/Combined Data.csv"
CLEANED = "data/cleaned_data.csv"
TRAIN = "data/train.csv"
VAL = "data/val.csv"
TEST = "data/test.csv"
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.1   # fraction of train for validation

def clean_text(s):
    if pd.isna(s):
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"http\S+", "", s)
    s = re.sub(r"@\w+", "", s)
    s = re.sub(r"[^0-9a-z\s\.\,\!\?]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def main():
    ensure_dirs()
    print("Loading dataset:", DATASET)
    df = pd.read_csv(DATASET, encoding='utf-8')
    # adjust column names if different
    if 'statement' not in df.columns or 'status' not in df.columns:
        raise ValueError("Expected columns 'statement' and 'status' in dataset.")
    df = df[['statement','status']].dropna().drop_duplicates().reset_index(drop=True)
    df['statement'] = df['statement'].apply(clean_text)
    df = df[df['statement'].str.len() > 2]  # drop very short
    df.to_csv(CLEANED, index=False)
    print("Cleaned saved to", CLEANED)
    # split
    train_val, test = train_test_split(df, test_size=TEST_SIZE, stratify=df['status'], random_state=RANDOM_SEED)
    train, val = train_test_split(train_val, test_size=VAL_SIZE, stratify=train_val['status'], random_state=RANDOM_SEED)
    train.to_csv(TRAIN, index=False)
    val.to_csv(VAL, index=False)
    test.to_csv(TEST, index=False)
    print("Train/Val/Test saved:", TRAIN, VAL, TEST)
    print("Label counts:", train['status'].value_counts().to_dict())

if __name__ == "__main__":
    main()
