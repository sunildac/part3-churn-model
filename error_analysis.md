# Error Analysis

The final threshold is `0.12`. False positives are customers the model would prioritize even though they did not churn. False negatives are missed churners and are more expensive for the business because no retention action would be triggered.

## Customer Examples
| customer_id | split | error_type | churn_next_60d | churn_probability | recency_days | frequency | monetary_value | support_ticket_count | days_since_last_event | interpretation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUST01246 | test | false_positive | 0 | 0.976 | 262.0 | 2.0 | 1850.08 | 1.0 | 60 | High churn risk driven by days since last event, recency days, active days. Manual review recommended. |
| CUST01411 | test | false_positive | 0 | 0.955 | 183.0 | 3.0 | 1379.77 | 2.0 | 51 | High churn risk driven by days since last event, recency days, active days. Manual review recommended. |
| CUST01864 | validation | false_positive | 0 | 0.922 | 221.0 | 1.0 | 519.75 | 0.0 | 44 | High churn risk driven by days since last event, recency days, monetary value. Manual review recommended. |
| CUST00961 | validation | false_positive | 0 | 0.918 | 151.0 | 5.0 | 2817.04 | 1.0 | 43 | High churn risk driven by days since last event, category diversity, active days. Manual review recommended. |
| CUST01325 | test | false_positive | 0 | 0.897 | 186.0 | 3.0 | 1339.45 | 2.0 | 43 | High churn risk driven by days since last event, recency days, active days. Manual review recommended. |
| CUST01294 | validation | false_positive | 0 | 0.121 | 3.0 | 1.0 | 750.26 | 0.0 | 0 | High churn risk driven by monetary value. Manual review recommended. |
| CUST02096 | validation | correct | 1 | 0.121 | 5.0 | 2.0 | 1424.87 | 0.0 | 0 | High churn risk; no single positive driver dominates the score. Near-threshold case used as residual-risk review. |
| CUST01247 | test | correct | 0 | 0.119 | 105.0 | 0.0 | 0.0 | 1.0 | 0 | Low churn risk driven by monetary value. Near-threshold case used as residual-risk review. |
| CUST00272 | validation | correct | 0 | 0.119 | 109.0 | 7.0 | 3859.68 | 0.0 | 1 | Low churn risk driven by category diversity. Near-threshold case used as residual-risk review. |
| CUST00279 | test | false_positive | 0 | 0.122 | 60.0 | 6.0 | 2872.45 | 1.0 | 0 | High churn risk driven by category diversity. Manual review recommended. |

## Observations
- False positives often have stale recency or support pressure but may still return without an offer.
- False negatives are usually customers with limited negative history but weak recent engagement.
- The retention workflow should review high-value false positives before applying costly incentives.
- Missed churners should be inspected for signals absent from the dataset, such as competitor activity, product stockouts, or offline support experiences.
