# Model Card: D2C 60-Day Churn Prediction

## Intended Use
This model estimates the probability that a customer will churn in the 60 days after the modeling snapshot. It is intended for retention prioritization, support recovery triage, and campaign holdout design.

## Not Intended For
- Denying service, warranty, refunds, or support.
- Automatically giving every high-risk customer a discount.
- Making decisions without monitoring margin, customer experience, and fairness risks.

## Data
Loaded user-provided CSV files from data/raw.

Features are built only from records dated on or before the snapshot date. Inputs include RFM behavior, support-ticket pressure, app/web activity, campaign engagement, return rate, category diversity, tenure, and loyalty tier.

## Performance Summary
Validation final model:
| threshold | accuracy | precision | recall | specificity | f1 | tp | fp | tn | fn | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.12 | 0.494 | 0.4637 | 1.0 | 0.1005 | 0.6336 | 147 | 170 | 19 | 0 | 0.8221 |

Test final model:
| threshold | accuracy | precision | recall | specificity | f1 | tp | fp | tn | fn | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.12 | 0.5506 | 0.5266 | 1.0 | 0.1012 | 0.6899 | 168 | 151 | 17 | 0 | 0.8632 |

Baseline validation:
| threshold | accuracy | precision | recall | specificity | f1 | tp | fp | tn | fn | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0.5625 | 0.0 | 0.0 | 1.0 | 0.0 | 0 | 0 | 189 | 147 | 0.5 |

## Decision Threshold
The selected threshold is `0.12`. It maximizes a simple retention utility assumption: true saved churn is worth more than outreach cost, while missed churn carries opportunity cost. The threshold should be recalibrated with real campaign economics.

## Top Drivers
| feature | direction | coefficient |
| --- | --- | --- |
| days_since_last_event | increases_risk | 1.0615 |
| recency_days | increases_risk | 0.4113 |
| monetary_value | decreases_risk | -0.2694 |
| active_days | decreases_risk | -0.211 |
| category_diversity | increases_risk | 0.2007 |
| return_rate | increases_risk | 0.1899 |
| event_count | decreases_risk | -0.1659 |
| tenure_days | decreases_risk | -0.1122 |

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
