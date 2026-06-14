# Part 3 - Churn Prediction Model & Model Card

This folder trains a 60-day churn model with leakage-aware customer features.

## Expected Raw Files

Place these files in `data/raw/`:

- `customers.csv`
- `orders.csv`
- `support_tickets.csv`
- `web_events_snapshot.csv`
- `churn_labels.csv`
- `intervention_history.csv`

The loader also accepts an optional event-level `web_events.csv` or optional `campaigns.csv` if a different extract is supplied.

If they are missing, deterministic demo data is generated so the workflow remains reproducible.

## Run

```bash
pip install -r requirements.txt
python src/churn_model.py
```

Or run `churn_model.ipynb`.

## Modeling Approach

- Baseline: global training-set churn prevalence.
- Stronger model: NumPy logistic regression trained from scratch.
- Threshold: selected on validation data using a simple retention-utility assumption.

## Outputs

- `model.pkl`
- `metrics.json`
- `error_analysis.md`
- `model_card.md`
- `outputs/model_feature_table.csv`
- `outputs/feature_importance.csv`
- `outputs/threshold_curve.csv`
- `outputs/scored_validation_test.csv`

Features are built only from data available on or before the snapshot date.
