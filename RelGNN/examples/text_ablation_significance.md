# Text ablation significance (paired bootstrap)

Generated: 2026-07-01T17:18:41.519599

Method: paired bootstrap on test set, B=500, seed=42.
Δ > 0: GloVe better (or lower MAE). p = two-sided bootstrap (H0: Δ=0).
sig: p<0.05 and 95% CI excludes 0.

| dataset | task | metric | n | Δ | 95% CI | p | sig |
|---------|------|--------|--:|--:|--------|--:|:---:|
| rel-amazon | item-churn | roc_auc | 166842 | +0.01507 | [+0.01412, +0.01598] | 0.0000 | yes |
| rel-amazon | item-ltv | mae | 178334 | +6.419 | [+6.249, +6.58] | 0.0000 | yes |
| rel-amazon | user-churn | roc_auc | 351885 | +0.002811 | [+0.002205, +0.003264] | 0.0000 | yes |
| rel-amazon | user-item-purchase | link_prediction_map | 393985 | +0.002743 | [+0.002606, +0.002852] | 0.0000 | yes |
| rel-amazon | user-item-rate | link_prediction_map | 292609 | +0.003595 | [+0.003348, +0.003819] | 0.0000 | yes |
| rel-amazon | user-item-review | link_prediction_map | 127021 | +0.001405 | [+0.001188, +0.001621] | 0.0000 | yes |
| rel-amazon | user-ltv | mae | 351885 | +0.1021 | [+0.08792, +0.1172] | 0.0000 | yes |
| rel-avito | ad-ctr | mae | 1816 | +0.0005312 | [+2.798e-06, +0.001125] | 0.0480 | yes |
| rel-avito | user-ad-visit | link_prediction_map | 36129 | -1.966e-05 | [-0.0002021, +0.0001846] | 0.8880 | no |
| rel-avito | user-clicks | roc_auc | 47996 | +0.02247 | [+0.01165, +0.03396] | 0.0000 | yes |
| rel-avito | user-visits | roc_auc | 36129 | +0.02332 | [+0.01844, +0.02851] | 0.0000 | yes |
| rel-hm | item-sales | mae | 105542 | +0.003092 | [+0.002813, +0.003407] | 0.0000 | yes |
| rel-hm | user-churn | roc_auc | 74575 | +0.003169 | [+0.002124, +0.004267] | 0.0000 | yes |
| rel-hm | user-item-purchase | link_prediction_map | 67144 | +0.001993 | [+0.001574, +0.002376] | 0.0000 | yes |
| rel-stack | post-post-related | link_prediction_map | 258 | +0.003745 | [-1.282e-06, +0.01008] | 0.2240 | no |
| rel-stack | post-votes | mae | 160903 | +0.0002898 | [+0.0001552, +0.0004269] | 0.0000 | yes |
| rel-stack | user-badge | roc_auc | 255360 | +0.02705 | [+0.0242, +0.02965] | 0.0000 | yes |
| rel-stack | user-engagement | roc_auc | 88137 | +0.01003 | [+0.007449, +0.01302] | 0.0000 | yes |
| rel-stack | user-post-comment | link_prediction_map | 758 | +0.004375 | [+0.0003208, +0.009167] | 0.0320 | yes |
| rel-trial | condition-sponsor-run | link_prediction_map | 2057 | +0.01202 | [+0.007714, +0.017] | 0.0000 | yes |
| rel-trial | site-sponsor-run | link_prediction_map | 27428 | +0.01096 | [+0.01006, +0.01197] | 0.0000 | yes |
| rel-trial | site-success | mae | 22617 | +0.1639 | [+0.157, +0.1712] | 0.0000 | yes |
| rel-trial | study-adverse | mae | 3098 | +11.37 | [+9.54, +13.12] | 0.0000 | yes |
| rel-trial | study-outcome | roc_auc | 825 | +0.05644 | [+0.02703, +0.08614] | 0.0000 | yes |
