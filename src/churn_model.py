from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churn_lib import (
    MODEL_FEATURES,
    auc_score,
    binary_metrics,
    build_customer_features,
    choose_threshold,
    explain_risk,
    feature_contributions,
    load_or_demo_data,
    markdown_table,
    predict_proba_from_artifact,
    save_json,
    save_model_artifact,
    snapshot_date,
    train_logistic_model,
    write_bar_svg,
)


def prepare_model_frame(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    as_of = snapshot_date(data)
    features = build_customer_features(data, as_of)
    labels = data["labels"].copy()
    labels["snapshot_date"] = pd.to_datetime(labels["snapshot_date"], errors="coerce")
    labels["churn_next_60d"] = pd.to_numeric(labels["churn_next_60d"], errors="coerce")
    if "split" not in labels.columns:
        rng = np.random.default_rng(2026)
        random_values = rng.random(len(labels))
        labels["split"] = np.select([random_values < 0.62, random_values < 0.82], ["train", "validation"], default="test")
    model_frame = features.merge(labels[["customer_id", "snapshot_date", "churn_next_60d", "split"]], on="customer_id", how="inner")
    model_frame = model_frame.dropna(subset=["churn_next_60d"]).copy()
    model_frame["churn_next_60d"] = model_frame["churn_next_60d"].astype(int)
    for feature in MODEL_FEATURES:
        if feature not in model_frame.columns:
            model_frame[feature] = 0
    model_frame[MODEL_FEATURES] = model_frame[MODEL_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    return model_frame


def _feature_importance(model: dict) -> pd.DataFrame:
    importance = pd.DataFrame(
        {
            "feature": model["feature_names"],
            "coefficient": model["weights"],
        }
    )
    importance["direction"] = np.where(importance["coefficient"] >= 0, "increases_risk", "decreases_risk")
    importance["absolute_weight"] = importance["coefficient"].abs()
    return importance.sort_values("absolute_weight", ascending=False).round(4)


def _write_error_analysis(path: Path, scored: pd.DataFrame, model: dict) -> None:
    scored = scored.copy()
    scored["predicted_class"] = (scored["churn_probability"] >= model["threshold"]).astype(int)
    scored["error_type"] = np.select(
        [
            (scored["predicted_class"] == 1) & (scored["churn_next_60d"] == 0),
            (scored["predicted_class"] == 0) & (scored["churn_next_60d"] == 1),
        ],
        ["false_positive", "false_negative"],
        default="correct",
    )
    fp = scored[scored["error_type"] == "false_positive"].sort_values("churn_probability", ascending=False).head(5)
    fn = scored[scored["error_type"] == "false_negative"].sort_values("churn_probability", ascending=True).head(5)
    examples = pd.concat([fp, fn], ignore_index=True)
    if len(examples) < 10:
        fill = scored[~scored["customer_id"].isin(examples["customer_id"])].assign(
            uncertainty=lambda df: (df["churn_probability"] - model["threshold"]).abs()
        ).sort_values("uncertainty").head(10 - len(examples))
        examples = pd.concat([examples, fill], ignore_index=True)

    examples["interpretation"] = examples.apply(
        lambda row: explain_risk(model, row) + (" Manual review recommended." if row["error_type"] != "correct" else " Near-threshold case used as residual-risk review."),
        axis=1,
    )
    table = examples[
        [
            "customer_id",
            "split",
            "error_type",
            "churn_next_60d",
            "churn_probability",
            "recency_days",
            "frequency",
            "monetary_value",
            "support_ticket_count",
            "days_since_last_event",
            "interpretation",
        ]
    ].round(3)
    content = f"""# Error Analysis

The final threshold is `{model["threshold"]:.2f}`. False positives are customers the model would prioritize even though they did not churn. False negatives are missed churners and are more expensive for the business because no retention action would be triggered.

## Customer Examples
{markdown_table(table, max_rows=10)}

## Observations
- False positives often have stale recency or support pressure but may still return without an offer.
- False negatives are usually customers with limited negative history but weak recent engagement.
- The retention workflow should review high-value false positives before applying costly incentives.
- Missed churners should be inspected for signals absent from the dataset, such as competitor activity, product stockouts, or offline support experiences.
"""
    path.write_text(content, encoding="utf-8")


def _write_model_card(path: Path, metrics: dict, importance: pd.DataFrame, source_note: str) -> None:
    top_features = importance.head(8)[["feature", "direction", "coefficient"]]
    card = f"""# Model Card: D2C 60-Day Churn Prediction

## Intended Use
This model estimates the probability that a customer will churn in the 60 days after the modeling snapshot. It is intended for retention prioritization, support recovery triage, and campaign holdout design.

## Not Intended For
- Denying service, warranty, refunds, or support.
- Automatically giving every high-risk customer a discount.
- Making decisions without monitoring margin, customer experience, and fairness risks.

## Data
{source_note}

Features are built only from records dated on or before the snapshot date. Inputs include RFM behavior, support-ticket pressure, app/web activity, campaign engagement, return rate, category diversity, tenure, and loyalty tier.

## Performance Summary
Validation final model:
{markdown_table(pd.DataFrame([metrics["final_model"]["validation"]]))}

Test final model:
{markdown_table(pd.DataFrame([metrics["final_model"]["test"]]))}

Baseline validation:
{markdown_table(pd.DataFrame([metrics["baseline"]["validation"]]))}

## Decision Threshold
The selected threshold is `{metrics["selected_threshold"]:.2f}`. It maximizes a simple retention utility assumption: true saved churn is worth more than outreach cost, while missed churn carries opportunity cost. The threshold should be recalibrated with real campaign economics.

## Top Drivers
{markdown_table(top_features)}

## Limitations
- Demo data is used when raw CSV files are absent; real performance must be re-estimated on the provided dataset.
- Churn labels may reflect historical campaign behavior and support operations, so model outputs can inherit process bias.
- The model does not observe competitor activity, offline retail purchases, inventory stockouts, or qualitative support notes.
- Logistic regression is interpretable, but non-linear interactions may be underfit.

## Ethical And Responsible Use
Retention scores should guide prioritization, not determine customer worth. The team should avoid targeting vulnerable customers with manipulative offers, should not reduce support quality for low-value customers, and should keep a holdout group to measure whether interventions help customers or merely discount revenue.

## Monitoring Needs
- Feature drift and missing-rate changes by source table.
- Prediction distribution and high-risk share by segment.
- Precision/recall once new labels arrive.
- Campaign lift, save rate, margin impact, and complaint outcomes.
- API latency/error rates if deployed through the scoring service.
"""
    path.write_text(card, encoding="utf-8")


def train_and_write_artifacts(base_dir: Path | None = None) -> dict[str, str]:
    base_dir = Path(base_dir or Path(__file__).resolve().parents[1])
    output_dir = base_dir / "outputs"
    artifact_dir = base_dir / "artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    data, source_note = load_or_demo_data(base_dir / "data" / "raw")
    model_frame = prepare_model_frame(data)
    train = model_frame[model_frame["split"] == "train"].copy()
    validation = model_frame[model_frame["split"] == "validation"].copy()
    test = model_frame[model_frame["split"] == "test"].copy()
    if train.empty or validation.empty or test.empty:
        raise ValueError("Train, validation, and test splits must all contain at least one row.")

    baseline_rate = float(train["churn_next_60d"].mean())
    baseline_val = np.full(len(validation), baseline_rate)
    baseline_test = np.full(len(test), baseline_rate)
    baseline_metrics_val = binary_metrics(validation["churn_next_60d"], baseline_val, threshold=0.5)
    baseline_metrics_val["roc_auc"] = auc_score(validation["churn_next_60d"], baseline_val)
    baseline_metrics_test = binary_metrics(test["churn_next_60d"], baseline_test, threshold=0.5)
    baseline_metrics_test["roc_auc"] = auc_score(test["churn_next_60d"], baseline_test)

    model = train_logistic_model(train)
    validation_probs = predict_proba_from_artifact(model, validation)
    selected_threshold, threshold_curve = choose_threshold(validation["churn_next_60d"], validation_probs)
    model["threshold"] = float(selected_threshold)
    model["training_metadata"] = {
        "source": source_note,
        "snapshot_date": str(snapshot_date(data).date()),
        "train_rows": int(len(train)),
        "validation_rows": int(len(validation)),
        "test_rows": int(len(test)),
        "training_churn_rate": round(float(train["churn_next_60d"].mean()), 4),
    }

    test_probs = predict_proba_from_artifact(model, test)
    train_probs = predict_proba_from_artifact(model, train)
    final_metrics_train = binary_metrics(train["churn_next_60d"], train_probs, threshold=model["threshold"])
    final_metrics_train["roc_auc"] = auc_score(train["churn_next_60d"], train_probs)
    final_metrics_val = binary_metrics(validation["churn_next_60d"], validation_probs, threshold=model["threshold"])
    final_metrics_val["roc_auc"] = auc_score(validation["churn_next_60d"], validation_probs)
    final_metrics_test = binary_metrics(test["churn_next_60d"], test_probs, threshold=model["threshold"])
    final_metrics_test["roc_auc"] = auc_score(test["churn_next_60d"], test_probs)

    metrics = {
        "source": source_note,
        "snapshot_date": str(snapshot_date(data).date()),
        "rows": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
        },
        "churn_rate": {
            "train": round(float(train["churn_next_60d"].mean()), 4),
            "validation": round(float(validation["churn_next_60d"].mean()), 4),
            "test": round(float(test["churn_next_60d"].mean()), 4),
        },
        "baseline": {
            "validation": baseline_metrics_val,
            "test": baseline_metrics_test,
        },
        "final_model": {
            "train": final_metrics_train,
            "validation": final_metrics_val,
            "test": final_metrics_test,
        },
        "selected_threshold": round(float(model["threshold"]), 4),
        "business_threshold_assumption": "TP save value=22, FP outreach cost=4, FN missed opportunity cost=12.",
    }

    threshold_curve.to_csv(output_dir / "threshold_curve.csv", index=False)
    scored_validation = validation.assign(churn_probability=validation_probs)
    scored_test = test.assign(churn_probability=test_probs)
    scored = pd.concat([scored_validation, scored_test], ignore_index=True)
    scored.to_csv(output_dir / "scored_validation_test.csv", index=False)
    model_frame.to_csv(output_dir / "model_feature_table.csv", index=False)

    importance = _feature_importance(model)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    write_bar_svg(importance.head(10).set_index("feature")["absolute_weight"], output_dir / "chart_feature_importance.svg", "Top Logistic Model Coefficients", "#6b5b95")

    for path in [base_dir / "model.pkl", artifact_dir / "model.pkl"]:
        save_model_artifact(model, path)
    save_json(metrics, base_dir / "metrics.json")
    save_json(metrics, output_dir / "metrics.json")
    _write_error_analysis(base_dir / "error_analysis.md", scored, model)
    _write_model_card(base_dir / "model_card.md", metrics, importance, source_note)

    return {
        "model": str(base_dir / "model.pkl"),
        "metrics": str(base_dir / "metrics.json"),
        "error_analysis": str(base_dir / "error_analysis.md"),
        "model_card": str(base_dir / "model_card.md"),
    }


if __name__ == "__main__":
    artifacts = train_and_write_artifacts()
    for name, path in artifacts.items():
        print(f"{name}: {path}")
