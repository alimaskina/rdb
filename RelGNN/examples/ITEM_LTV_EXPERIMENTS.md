# rel-amazon / item-ltv — эксперименты

Цель: воспроизвести **test MAE ~48.8** с нуля (paper **48.77**, HF eval **48.63**).

---

## 1. Дефолтный сетап не воспроизводит

`relgnn_train_node.py` по умолчанию: `lr=0.005`, 10 epochs, 500 steps/epoch, без scheduler.

| Setup | test MAE |
|-------|----------|
| GloVe, default | 54.98 |
| TF-IDF, default | 55.13 |
| HF checkpoint (eval) | 48.63 |
| Full text zero (HF ablation) | 55.07 |

HF eval подтверждает, что модель и данные корректны; проблема в гиперах для scratch-обучения.

---

## 2. Поиск гиперпараметров

Перебирали lr, scheduler, epochs, архитектуру, сэмплинг (GloVe, seed 42):

| Изменение | test MAE |
|-----------|----------|
| lr=0.005 (default) | ~55 |
| lr=0.0005, cosine, 50ep, patience=12 | **48.73** |
| lr=0.0007, cosine, 40ep | 48.81 |
| lr=0.001, cosine, 30ep | 49.48 |
| channels=256, heads=16 | 50.53 |
| 4 layers | 52.76 |
| bidirectional + nbr=256 | 52.91 |

**Рабочий рецепт** (`./run_item_ltv_train.sh lr0005`):

```
lr=0.0005, cosine, 50 epochs, patience=12
weight_decay=1e-4, grad_clip=1.0, max_steps_per_epoch=2000
channels=128, num_heads=8, seed=42
```

Критичен lr (0.005 → 0.0005); без cosine и длинного обучения тоже не сходится.

---

## 3. Дальнейшие эксперименты

### Text embedders

Гипотеза: другой способ кодировать текст даст лучше GloVe.

| Embedder | test MAE |
|----------|----------|
| **TF-IDF** | **48.48** |
| Hybrid GloVe+TF-IDF | 48.51 |
| GloVe | 48.73 |
| miniLM | 48.97 |
| product_concat | 49.29 |
| review_pool | 49.80 |
| product_concat + review_pool | 50.34 |
| mpnet | OOM |

TF-IDF — лучший scratch; сложные конструкции не помогают.

### Column ablation

Гипотеза: понять, какие текстовые колонки важны. HF checkpoint, eval-only, обнуление одной колонки. Baseline: **48.65**.

| Column | MAE | Δ |
|--------|-----|---|
| review_summary | 48.87 | +0.22 |
| description | 49.22 | +0.57 |
| title | 49.57 | +0.92 |
| brand | 49.65 | +1.00 |
| customer_name | 49.91 | +1.26 |

`customer_name` критичен (единственная фича customer-нод). `review_summary` почти не влияет.

### Sentiment (VADER)

Гипотеза: тональность отзывов даст сигнал сверх `rating`. Фичи: `review.sentiment`, `product.review_sentiment_mean` (`--extra-features sentiment`).

| Setup | test MAE |
|-------|----------|
| GloVe + sentiment | 49.31 |
| TF-IDF + sentiment | 49.29 |

Не помогло: `rating` уже несёт тональность.

### Ensemble GloVe + TF-IDF

Гипотеза: усреднение двух сильных моделей. Статус: **в процессе** (перетренировка baseline после перезаписи чекпоинтов sentiment-ранами). GloVe retrain: 48.49; TF-IDF ~24/50.

---

## Справка

| Источник | test MAE |
|----------|----------|
| Paper | 48.77 |
| HF checkpoint | 48.63 |
| Лучший scratch (TF-IDF) | 48.48 |

Код: `relgnn_train_node.py`, `text_embedder.py`, `features.py`, `ensemble_item_ltv.py`, `run_item_ltv_train.sh`.
