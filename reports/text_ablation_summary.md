nj# Text ablation: отключение текста (GloVe vs zero)

**Дата:** 2026-07-01  
**Модель:** RelGNN, один и тот же checkpoint  
**Аблейшн:** все text-колонки → zero-эмбеддинги 300-d; граф и остальные фичи без изменений

## Итог

| | |
|---|---|
| Задач всего | 24 |
| GloVe лучше zero (Δ > 0) | 22 |
| Без эффекта (Δ ≈ 0) | 1 |
| Статистически значимо (bootstrap, p < 0.05) | 22 |

**Вывод:** текст даёт полезный сигнал на большинстве задач; граф/другие фичи доминируют только на `rel-avito/user-ad-visit`.

## Результаты по задачам

Δ — абсолютный прирост GloVe над zero (положительный = текст помогает).  
Δ% — относительный прирост к zero: для ROC-AUC/MAP `(GloVe − zero) / zero`, для MAE `(zero − GloVe) / zero`.  
**Жирным** — top-5 по относительному приросту.

| dataset | task | metric | GloVe | zero | Δ | Δ% | sig |
|---------|------|--------|------:|-----:|--:|---:|:---:|
| rel-amazon | item-churn | ROC-AUC | 0.8274 | 0.8123 | +0.0151 | +1.9% | yes |
| rel-amazon | item-ltv | MAE | 48.65 | 55.07 | +6.42 | +11.7% | yes |
| rel-amazon | user-churn | ROC-AUC | 0.7101 | 0.7072 | +0.0028 | +0.4% | yes |
| rel-amazon | user-ltv | MAE | 14.22 | 14.33 | +0.102 | +0.7% | yes |
| rel-amazon | user-item-purchase | MAP | 0.00825 | 0.00550 | +0.00274 | **+49.8%** | yes |
| rel-amazon | user-item-rate | MAP | 0.00924 | 0.00565 | +0.00359 | **+63.6%** | yes |
| rel-amazon | user-item-review | MAP | 0.00548 | 0.00407 | +0.00141 | **+34.5%** | yes |
| rel-avito | ad-ctr | MAE | 0.0374 | 0.0379 | +0.00053 | +1.4% | yes |
| rel-avito | user-ad-visit | MAP | 0.0394 | 0.0394 | ~0 | −0.05% | no |
| rel-avito | user-clicks | ROC-AUC | 0.6852 | 0.6627 | +0.0225 | +3.4% | yes |
| rel-avito | user-visits | ROC-AUC | 0.6619 | 0.6386 | +0.0233 | +3.7% | yes |
| rel-hm | item-sales | MAE | 0.0542 | 0.0573 | +0.00309 | +5.4% | yes |
| rel-hm | user-churn | ROC-AUC | 0.7100 | 0.7068 | +0.00317 | +0.4% | yes |
| rel-hm | user-item-purchase | MAP | 0.0281 | 0.0261 | +0.00199 | +7.6% | yes |
| rel-stack | post-post-related | MAP | 0.1131 | 0.1094 | +0.00375 | +3.4% | no |
| rel-stack | post-votes | MAE | 0.0651 | 0.0654 | +0.00029 | +0.4% | yes |
| rel-stack | user-badge | ROC-AUC | 0.8887 | 0.8617 | +0.0271 | +3.1% | yes |
| rel-stack | user-engagement | ROC-AUC | 0.9063 | 0.8962 | +0.0100 | +1.1% | yes |
| rel-stack | user-post-comment | MAP | 0.1395 | 0.1351 | +0.00438 | +3.2% | yes |
| rel-trial | condition-sponsor-run | MAP | 0.1165 | 0.1045 | +0.0120 | +11.5% | yes |
| rel-trial | site-sponsor-run | MAP | 0.1921 | 0.1811 | +0.0110 | +6.1% | yes |
| rel-trial | site-success | MAE | 0.294 | 0.458 | +0.164 | **+35.8%** | yes |
| rel-trial | study-adverse | MAE | 44.4 | 55.7 | +11.4 | **+20.4%** | yes |
| rel-trial | study-outcome | ROC-AUC | 0.7173 | 0.6609 | +0.0564 | +8.5% | yes |

## Крупнейший вклад текста (top-5 по Δ%)

| dataset | task | metric | Δ | Δ% |
|---------|------|--------|--:|---:|
| rel-amazon | user-item-rate | MAP | +0.00359 | +63.6% |
| rel-amazon | user-item-purchase | MAP | +0.00274 | +49.8% |
| rel-trial | site-success | MAE | +0.164 | +35.8% |
| rel-amazon | user-item-review | MAP | +0.00141 | +34.5% |
| rel-trial | study-adverse | MAE | +11.4 | +20.4% |

## Источники

- Полный отчёт: `RelGNN/examples/text_ablation_report.md`
- Bootstrap: `RelGNN/examples/text_ablation_significance.md`
- JSON: `RelGNN/examples/text_ablation_results.json`, `text_ablation_significance.json`
