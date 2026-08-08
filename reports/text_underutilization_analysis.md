# RelBench: датасеты с недоиспользованием текстовой информации

Дата анализа: 2026-06-18  
Контекст: дефолтный пайплайн RelBench (`get_stype_proposal` → GloVe 300d frozen → `LinearEmbeddingEncoder` → ResNet → GraphSAGE).

См. также:
- [text_like_stype_stats.md](./text_like_stype_stats.md) — все string/object колонки и inferred stype
- [full_stype_stats.md](./full_stype_stats.md) — полная статистика по 747 колонкам

---

## Общая проблема пайплайна

Почему «недоиспользование» текста возможно даже когда колонки попали в `text_embedded`:

1. **Один слабый embedder на всё** — `sentence-transformers/average_word_embeddings_glove.6B.300d`, без fine-tune.
2. **Одинаковая обработка** коротких ID (`"AL"`, ORCID) и длинных абзацев (Abstract, review).
3. **Текст «замораживается»** при materialize — в обучении крутится только `Linear(300→128)`.
4. **Текст часто на соседних таблицах** — для `user-churn` сигнал из миллионов отзывов надо протащить через граф; при дефолтном neighbor sampling он легко теряется.
5. **Autocomplete v2** намеренно **вырезает** самые текстовые колонки (anti-leakage).

Из 177 колонок с `text_embedded` **110 имеют med chars ≤ 20** — это скорее high-cardinality строки, чем natural language.

---

## Tier 1 — высокий потенциал текста, сильное недоиспользование

### rel-amazon

**Богатый текст:**
- `review.review_text` — med 238 символов, 12.6M строк
- `product.description` — med 339
- `product.title`, `review.summary`

**Задачи, где текст важен:**

| Задача | Почему текст важен |
|--------|-------------------|
| `item-ltv`, `item-churn` | Описание и тон отзывов отражают качество и спрос товара |
| `user-ltv`, `user-churn` | Стиль и тематика отзывов характеризуют поведение пользователя |
| `user-item-purchase`, `user-item-rate` | Match между preferences пользователя и семантикой товара |
| `review-rating` (autocomplete) | **review_text и summary удаляются** из графа (`remove_columns`) |

**Почему недоиспользуется:**
- GloVe слабо ловит sentiment, сарказм и domain-specific лексику отзывов.
- 12M отзывов на таблице `review`; для предсказания на `customer`/`product` нужен multi-hop через GNN.
- Задача `user-item-review` использует **длину** `review_text > 300` в SQL, но не семантику embedding'а.
- Autocomplete по рейтингу намеренно отрезает самый сильный текстовый сигнал.

---

### rel-arxiv

**Богатый текст:**
- `papers.Abstract` — med **1088** символов
- `papers.Title` — med 76

**Задачи, где текст важен:**

| Задача | Почему текст важен |
|--------|-------------------|
| `paper-citation` | Тема, новизна и качество работы — в абстракте |
| `author-category` | Research area видна из текстов статей автора |
| `paper-paper-cocitation` | Семантическая близость статей |

**Почему недоиспользуется:**
- GloVe не заточен под научный язык (методы, ablations, domain terms).
- Граф цитирований даёт сильный structural signal — текст может проигрывать topology при слабом embedder'е.
- `DOI`, `arXiv_Code` тоже идут в `text_embedded` — шум, не семантика.

---

### rel-stack (Stack Overflow)

**Богатый текст:**
- `posts.Body` — med **911**, HTML + LaTeX
- `postHistory.Text` — med 378
- `comments.Text` — med 192
- `posts.Title`, `posts.Tags`

**Задачи, где текст важен:**

| Задача | Почему текст важен |
|--------|-------------------|
| `post-votes` | Качество формулировки и полнота ответа — в Body |
| `user-engagement` | Темы и стиль постов пользователя |
| `post-post-related` | Семантическая близость вопросов |
| `user-post-comment` | Тематический overlap |

**Почему недоиспользуется:**
- Body содержит HTML и `\(...\)` LaTeX; GloVe на сырой разметке даёт слабый signal.
- Текст размазан по `posts`, `postHistory`, `comments` — агрегация на user/post через граф нетривиальна.
- Для `post-votes` текст на той же сущности (потенциал выше), но embedder всё равно generic.

---

### rel-trial (ClinicalTrials)

**Богатый текст:**
- `studies.detailed_descriptions` — med **1202** (34% null)
- `eligibilities.criteria` — med 756
- `studies.brief_summaries` — med 390
- `outcomes.description` и др.

**Задачи, где текст важен:**

| Задача | Почему текст важен |
|--------|-------------------|
| `study-outcome` | Дизайн, endpoints, population — в protocol text |
| `study-adverse` | Тип вмешательства, дозировки — в descriptions |
| `site-success` | Inclusion/exclusion criteria → набор пациентов |

**Почему недоиспользуется:**
- Нужен clinical/biomedical NLP, не GloVe.
- 51 `text_embedded` колонка, но много sparse/null полей.
- Короткие поля (`p_value_modifier`, `phase`) смешаны с длинными — один embedder на всё.
- Outcome частично закодирован в структуре (`outcome_analyses.p_value`) — текст protocol'а может игнорироваться.

---

## Tier 2 — текст важен, но меньше объём или уже signal

### rel-hm (H&M fashion)

**Текст:** `article.detail_desc` (med 132); остальное — короткие labels.

**Задачи:** `user-item-purchase`, `user-churn`, `item-sales`.

**Почему важен:** стиль/материал/крой в `detail_desc` → match с taste пользователя.

**Почему недоиспользуется:** по сути одна содержательная text-колонка; GloVe слаб для fashion-лексики; покупки могут объясняться price + category + temporal patterns без текста.

---

### rel-avito

**Текст:** всего 2 колонки — `AdsInfo.Title`, `SearchInfo.SearchQuery`.

**Задачи:** `ad-ctr` — CTR напрямую зависит от заголовка и поискового запроса.

**Почему важен:** main features для relevance/CTR в search ads.

**Почему недоиспользуется:** мало колонок, но они ключевые; GloVe без query–ad matching; граф (user, location, category) может перебить слабый text signal.

---

### rel-ratebeer

**Текст:** `beer_ratings.comments` (11.8M, med 212), `beers.description`, `place_ratings.comments`, `beers.tags`.

**Задачи:** `user-beer-liked`, `user-churn`, `beer-churn`, recommendation tasks.

**Почему важен:** вкусовые описания и sensory language в comments → preference.

**Почему недоиспользуется:**
- 59 `text_embedded`, но половина — phone, postal_code, hours (шум).
- Autocomplete `beer_ratings-total_score` удаляет `comments`, `aroma`, `flavor`, `mouthfeel`, `appearance`, `overall`.
- Тот же GloVe + graph over structured brewery/beer metadata.

---

## Tier 3 — текст формально есть, семантически слабый

| Датасет | Почему не в фокусе |
|---------|-------------------|
| `rel-f1` | 13 string-колонок — имена, коды; задачи про позиции/результаты гонок |
| `rel-salt` | ERP-коды (`SALESDOCUMENTTYPE`, …), не natural language |
| `rel-event` | city/country/locale — гео-строки; attendance больше от social graph |

---

## Сводная таблица

| Датасет | Сильнейший текст | Ключевые задачи | Главная причина недоиспользования |
|---------|------------------|-----------------|-----------------------------------|
| **rel-amazon** | review_text, description | LTV, churn, purchase | GloVe + sentiment; текст на соседней таблице; autocomplete режет text |
| **rel-arxiv** | Abstract | paper-citation, author-category | GloVe vs science; graph citations доминируют |
| **rel-stack** | posts.Body | post-votes, engagement | HTML/LaTeX; GloVe |
| **rel-trial** | detailed_descriptions, criteria | study-outcome, adverse | clinical NLP; null/sparse; шум в 51 col |
| **rel-hm** | detail_desc | purchase, churn | 1 rich column; fashion semantics |
| **rel-avito** | Title, SearchQuery | ad-ctr | мало cols, но критичны; weak query-ad match |
| **rel-ratebeer** | comments, descriptions | liked, churn | шум в 59 cols; autocomplete режет comments |

---

## Направления улучшения (не реализовано)

1. **Domain embedders** — SciBERT / PubMedBERT / e-commerce sentence-transformers вместо GloVe.
2. **Разделение колонок по длине** — med chars > 50 → text; ≤ 20 → categorical / hash embedding.
3. **Агрегация текста на entity** — mean-pool review embeddings → `product`/`user` node features до GNN.
4. **Task-aware text** — для `post-votes` embed только `Body`; для CTR — title × query interaction.
5. **Autocomplete benchmark split** — отдельные режимы «with text» vs «without» (сейчас anti-leakage = без текста by design).

---

## Autocomplete: явное удаление текстовых колонок

| Датасет | Задача | Удалённые text-колонки |
|---------|--------|------------------------|
| rel-amazon | `review-rating` | `review_text`, `summary` |
| rel-ratebeer | `beer_ratings-total_score` | `comments`, `aroma`, `flavor`, `mouthfeel`, `appearance`, `overall`, … |
| rel-stack | `badges-TagBased` | `badges.Name`, `badges.TagBased` |

Полный список `remove_columns` — в `repo/relbench/tasks/__init__.py`.
