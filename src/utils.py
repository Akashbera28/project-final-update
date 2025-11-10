# src/utils.py
import os
import json
from collections import Counter

def ensure_dirs():
    for d in ["data", "models", "outputs"]:
        os.makedirs(d, exist_ok=True)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
