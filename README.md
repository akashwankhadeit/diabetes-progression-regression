# Diabetes Progression Regression

Predicts diabetes progression one year after baseline using 442 patient records and 10 features (scikit-learn diabetes dataset).

## Results

Linear Regression was selected by 5-fold cross-validation.

| Test metric | Score |
|---|---|
| R² | 0.453 |
| RMSE | 53.85 |
| MAE | 42.79 |

## Run

```bash
pip install -r requirements.txt
python diabetes_regression.py
```

Charts and metrics are saved in `reports/`.

See [Project_Documentation.docx](Project_Documentation.docx) for the full write-up. For learning purposes only.
