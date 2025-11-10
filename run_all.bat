@echo off
echo =====================================
echo 1) Data prep...
python src\data_prep.py
echo =====================================
echo 2) Baseline (TF-IDF + LogisticRegression)...
python src\baseline.py
echo =====================================
echo 3) Train RoBERTa (small run for smoke test)...
python src\train_roberta.py --quick
echo =====================================
echo 4) Evaluate...
python src\evaluate.py
echo =====================================
echo 5) Explainability...
python src\explainability.py
echo =====================================
echo Done. Check outputs/ for metrics and plots.
pause
