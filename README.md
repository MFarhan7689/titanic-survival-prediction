# Multi-Model Ensemble for Noisy Data Classification

Complex Computing Problem (CLO 2): a machine learning pipeline on the Titanic Survival dataset (891 passengers).

## What is inside

| File | Description |
|---|---|
| `Titanic_Ensemble_Classification.ipynb` | Jupyter Notebook: preprocessing, Decision Tree / Naive Bayes / SVM with cross-validation, pruning, regularization, Bagging, metrics, confusion matrices |
| `Report_Titanic_Ensemble.docx` / `.pdf` | Short report (2 pages): preprocessing decisions, model comparison, observations and conclusion |
| `data/titanic.csv` | Titanic dataset (source: https://github.com/datasciencedojo/datasets) |
| `requirements.txt` | Python libraries needed |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Titanic_Ensemble_Classification.ipynb
```

Run the notebook from the repository folder (it reads `data/titanic.csv`). All cells use a fixed random seed (42), so the results are reproducible.

## Results (test set)

| Model | CV Acc. | Test Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Decision Tree (pruned) | 0.815 | 0.777 | 0.809 | 0.551 | 0.655 |
| Naive Bayes | 0.757 | 0.749 | 0.654 | 0.739 | 0.694 |
| SVM (tuned) | 0.824 | 0.782 | 0.788 | 0.594 | 0.678 |
| Bagging (ensemble) | 0.816 | 0.782 | 0.812 | 0.565 | 0.667 |
