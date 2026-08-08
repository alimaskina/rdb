# RelGNN text ablation: GloVe vs zero embeddings

Generated: 2026-07-01T13:48:08.666969

Method: same pretrained checkpoint; only materialized text features differ.
Zero = all text columns embedded as 300-d zeros (graph + other features unchanged).

| dataset | task | GloVe | zero | Δ (text helps) | status |
|---------|------|------:|-----:|---------------:|--------|
| rel-amazon | item-churn | 0.8274 | 0.8123 | +0.01507 | ok |
| rel-amazon | item-ltv | 48.65 | 55.07 | +6.419 | ok |
| rel-amazon | user-churn | 0.7101 | 0.7072 | +0.002811 | ok |
| rel-amazon | user-item-purchase | 0.008247 | 0.005505 | +0.002743 | ok |
| rel-amazon | user-item-rate | 0.009245 | 0.00565 | +0.003595 | ok |
| rel-amazon | user-item-review | 0.005477 | 0.004072 | +0.001405 | ok |
| rel-amazon | user-ltv | 14.22 | 14.33 | +0.1021 | ok |
| rel-avito | ad-ctr | 0.03736 | 0.03789 | +0.0005312 | ok |
| rel-avito | user-ad-visit | 0.03943 | 0.03945 | -2.514e-05 | ok |
| rel-avito | user-clicks | 0.6852 | 0.6627 | +0.02247 | ok |
| rel-avito | user-visits | 0.6619 | 0.6386 | +0.02332 | ok |
| rel-hm | item-sales | 0.05421 | 0.05731 | +0.003092 | ok |
| rel-hm | user-churn | 0.71 | 0.7068 | +0.003169 | ok |
| rel-hm | user-item-purchase | 0.02807 | 0.02608 | +0.001993 | ok |
| rel-stack | post-post-related | 0.1131 | 0.1094 | +0.003745 | ok |
| rel-stack | post-votes | 0.06511 | 0.0654 | +0.0002898 | ok |
| rel-stack | user-badge | 0.8887 | 0.8617 | +0.02705 | ok |
| rel-stack | user-engagement | 0.9063 | 0.8962 | +0.01003 | ok |
| rel-stack | user-post-comment | 0.1395 | 0.1351 | +0.004375 | ok |
| rel-trial | condition-sponsor-run | 0.1165 | 0.1045 | +0.01202 | ok |
| rel-trial | site-sponsor-run | 0.1921 | 0.1811 | +0.01097 | ok |
| rel-trial | site-success | 0.2936 | 0.4575 | -0.1639 | ok |
| rel-trial | study-adverse | 44.36 | 55.73 | -11.37 | ok |
| rel-trial | study-outcome | 0.7173 | 0.6609 | +0.05644 | ok |

## Dataset text context

- **rel-amazon**: 6 text cols; review_text med 238 chars, product.description med 339
- **rel-stack**: 15 text cols; posts.Body med 911, postHistory.Text med 378
- **rel-trial**: 51 text cols; detailed_descriptions med 1202, criteria med 756
- **rel-hm**: 12 text cols; article.detail_desc med 132
- **rel-avito**: 2 text cols; AdsInfo.Title med 23 (short but ad-centric tasks)

Δ > 0: GloVe text beats zero (text adds signal at inference with this checkpoint).
Δ ≈ 0: text barely used; graph/other features dominate.
