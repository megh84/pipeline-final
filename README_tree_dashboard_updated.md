# Tree Model Pipelines Dashboard

This version removes `matplotlib` and uses **Streamlit native charts** instead.

## Files

- `tree_dashboard_app_updated.py` → updated Streamlit dashboard
- `tree_pipelines.py` → pipeline code
- `requirements_tree_dashboard_updated.txt` → dependencies without matplotlib
- `simulated_dataset.csv` → dataset

## Included pipeline families

1. Decision Tree
2. Random Forest
3. Extra Trees
4. Gradient Boosting
5. HistGradient Boosting

Each family is implemented for:
- regression
- classification

## How to run

```bash
pip install -r requirements_tree_dashboard_updated.txt
streamlit run tree_dashboard_app_updated.py
```

## Dataset requirements

Your CSV should contain:
- predictor columns
- `y_continuous`
- `y_binary`

If the CSV is missing, the dashboard can generate sample data automatically.
