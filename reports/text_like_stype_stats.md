# RelBench: только текстовые / string колонки

См. также: [text_underutilization_analysis.md](./text_underutilization_analysis.md) — датасеты, где текст важен, но недоиспользуется.

Критерий: pandas dtype = `object` или string.
Pipeline infer: `get_stype_proposal()` на сэмпле до 1000 строк.

Таблица колонок **отсортирована по med chars (убывание)**.

## Итого

| | count |
|---|------:|
| Датасетов в бенчмарке (core rel-*) | 10 |
| **Всего колонок во всех таблицах** | **747** |
| **String/object колонок (текстовые)** | **232** |
| → `text_embedded` | 177 |
| → `categorical` (строка, мало категорий) | 46 |
| → `timestamp` (строка распознана как дата) | 8 |
| → `multicategorical` | 1 |

Доля string-колонок от всех: **31.1%**

## Длина текста среди `text_embedded` (177 колонок)

По медиане числа символов:

| bucket | колонок |
|--------|--------:|
| ≤20 (short/id-like) | 110 |
| 21-50 | 31 |
| 51-200 | 23 |
| 201-1000 | 11 |
| >1000 (long) | 2 |

## По датасетам

| dataset | string cols | text_embedded | categorical | timestamp | multicat |
|---------|------------:|--------------:|------------:|----------:|---------:|
| rel-amazon | 7 | 6 | 0 | 0 | 1 |
| rel-arxiv | 6 | 6 | 0 | 0 | 0 |
| rel-avito | 2 | 2 | 0 | 0 | 0 |
| rel-event | 8 | 6 | 2 | 0 | 0 |
| rel-f1 | 14 | 13 | 0 | 1 | 0 |
| rel-hm | 17 | 12 | 5 | 0 | 0 |
| rel-ratebeer | 68 | 59 | 3 | 6 | 0 |
| rel-salt | 11 | 7 | 3 | 1 | 0 |
| rel-stack | 18 | 15 | 3 | 0 | 0 |
| rel-trial | 81 | 51 | 30 | 0 | 0 |

## Все string/object колонки (по med chars ↓)

| dataset | table | column | → stype | rows | null% | unique | med chars | p95 |
|---------|-------|--------|---------|-----:|------:|-------:|----------:|----:|
| rel-trial | studies | detailed_descriptions | `text_embedded` | 249,730 | 34.05% | 163,477 | 1202 | 5637 |
| rel-arxiv | papers | Abstract | `text_embedded` | 193,696 | 0.0% | 193,690 | 1088 | 1796 |
| rel-stack | posts | Body | `text_embedded` | 333,893 | 0.15% | 333,356 | 911 | 3526 |
| rel-trial | eligibilities | criteria | `text_embedded` | 249,730 | 0.01% | 247,382 | 756 | 4277 |
| rel-ratebeer | beer_styles | description | `text_embedded` | 157 | 0.64% | 156 | 638 | 1147 |
| rel-ratebeer | beers | tags | `text_embedded` | 751,524 | 29.18% | 302,132 | 431 | 1425 |
| rel-trial | studies | brief_summaries | `text_embedded` | 249,730 | 0.0% | 248,419 | 390 | 1792 |
| rel-stack | postHistory | Text | `text_embedded` | 1,175,368 | 9.78% | 960,745 | 378 | 3012 |
| rel-amazon | product | description | `text_embedded` | 506,012 | 7.19% | 294,738 | 339 | 2042 |
| rel-ratebeer | place_ratings | comments | `text_embedded` | 343,179 | 1.13% | 320,762 | 297 | 955 |
| rel-trial | outcomes | description | `text_embedded` | 411,933 | 8.77% | 311,350 | 265 | 846 |
| rel-amazon | review | review_text | `text_embedded` | 12,644,508 | 0.01% | 11,704,252 | 238 | 2265 |
| rel-ratebeer | beer_ratings | comments | `text_embedded` | 11,847,969 | 0.09% | 10,210,802 | 212 | 608 |
| rel-stack | comments | Text | `text_embedded` | 623,967 | 0.0% | 621,044 | 192 | 559 |
| rel-trial | outcome_analyses | other_analysis_description | `text_embedded` | 225,846 | 99.23% | 919 | 143 | 543 |
| rel-ratebeer | beers | description | `text_embedded` | 751,524 | 30.62% | 476,428 | 137 | 611 |
| rel-trial | outcome_analyses | non_inferiority_description | `text_embedded` | 225,846 | 88.33% | 9,342 | 133 | 427 |
| rel-hm | article | detail_desc | `text_embedded` | 105,542 | 0.39% | 43,404 | 132 | 266 |
| rel-trial | outcomes | population | `text_embedded` | 411,933 | 22.72% | 125,182 | 130 | 339 |
| rel-trial | studies | official_title | `text_embedded` | 249,730 | 2.04% | 243,351 | 127 | 249 |
| rel-trial | designs | intervention_model_description | `text_embedded` | 249,093 | 91.36% | 19,979 | 119 | 746 |
| rel-trial | designs | masking_description | `text_embedded` | 249,093 | 95.43% | 9,874 | 118 | 613 |
| rel-trial | outcome_analyses | ci_upper_limit_na_comment | `text_embedded` | 225,846 | 99.97% | 18 | 114 | 174 |
| rel-trial | eligibilities | population | `text_embedded` | 249,730 | 80.29% | 47,239 | 111 | 494 |
| rel-trial | outcome_analyses | method_description | `text_embedded` | 225,846 | 80.5% | 10,392 | 101 | 148 |
| rel-trial | studies | baseline_population | `text_embedded` | 249,730 | 92.57% | 15,706 | 101 | 321 |
| rel-trial | outcome_analyses | groups_description | `text_embedded` | 225,846 | 40.24% | 60,425 | 99 | 424 |
| rel-trial | outcome_analyses | estimate_description | `text_embedded` | 225,846 | 80.35% | 13,120 | 97 | 241 |
| rel-stack | users | AboutMe | `text_embedded` | 255,360 | 80.54% | 47,460 | 96 | 725 |
| rel-trial | outcome_analyses | p_value_description | `text_embedded` | 225,846 | 70.29% | 15,782 | 95 | 248 |
| rel-trial | studies | brief_title | `text_embedded` | 249,730 | 0.0% | 248,992 | 81 | 150 |
| rel-arxiv | papers | Title | `text_embedded` | 193,696 | 0.0% | 193,670 | 76 | 127 |
| rel-trial | outcomes | title | `text_embedded` | 411,933 | 0.0% | 340,156 | 65 | 156 |
| rel-hm | customer | postal_code | `text_embedded` | 1,371,980 | 0.0% | 352,899 | 64 | 64 |
| rel-ratebeer | brewers | description | `text_embedded` | 50,013 | 79.21% | 9,365 | 58 | 351 |
| rel-stack | posts | Title | `text_embedded` | 333,893 | 50.96% | 163,647 | 57 | 105 |
| rel-amazon | product | category | `multicategorical` | 506,012 | 3.73% | list | 54 | 70 |
| rel-amazon | product | title | `text_embedded` | 506,012 | 0.0% | 494,029 | 43 | 107 |
| rel-stack | posts | Tags | `text_embedded` | 333,893 | 50.96% | 106,534 | 43 | 81 |
| rel-ratebeer | brewers | hours | `text_embedded` | 50,013 | 67.49% | 14,337 | 41 | 99 |
| rel-ratebeer | places | hours | `text_embedded` | 86,061 | 27.69% | 48,603 | 39 | 102 |
| rel-trial | studies | biospec_description | `text_embedded` | 249,730 | 95.94% | 7,821 | 39 | 413 |
| rel-trial | eligibilities | gender_description | `text_embedded` | 249,730 | 98.78% | 2,446 | 38 | 174 |
| rel-arxiv | authors | ORCID | `text_embedded` | 143,691 | 0.0% | 143,691 | 36 | 36 |
| rel-ratebeer | brewers | msrepl_tran_version | `text_embedded` | 50,013 | 0.0% | 50,012 | 36 | 36 |
| rel-ratebeer | places | description | `text_embedded` | 86,061 | 93.05% | 4,776 | 36 | 243 |
| rel-ratebeer | states | msrepl_tran_version | `text_embedded` | 622 | 0.0% | 622 | 36 | 36 |
| rel-stack | postHistory | RevisionGUID | `text_embedded` | 1,175,368 | 0.0% | 778,914 | 36 | 36 |
| rel-trial | facilities | name | `text_embedded` | 453,233 | 0.0% | 453,232 | 36 | 78 |
| rel-amazon | product | brand | `text_embedded` | 506,012 | 0.0% | 239,719 | 32 | 39 |
| rel-ratebeer | states | State | `text_embedded` | 622 | 0.0% | 620 | 32 | 32 |
| rel-ratebeer | places | website | `text_embedded` | 86,061 | 23.96% | 61,222 | 29 | 59 |
| rel-ratebeer | places | scene | `text_embedded` | 86,061 | 94.09% | 4,594 | 28 | 72 |
| rel-stack | postHistory | Comment | `text_embedded` | 1,175,368 | 60.77% | 125,618 | 28 | 78 |
| rel-trial | reported_event_totals | classification | `categorical` | 383,064 | 0.0% | 3 | 27 | 29 |
| rel-arxiv | papers | DOI | `text_embedded` | 193,696 | 0.0% | 193,696 | 26 | 31 |
| rel-ratebeer | beers | name | `text_embedded` | 751,524 | 0.0% | 751,191 | 26 | 47 |
| rel-ratebeer | beers | name_plain | `text_embedded` | 751,524 | 0.0% | 751,320 | 26 | 46 |
| rel-ratebeer | brewers | website | `text_embedded` | 50,013 | 0.03% | 42,207 | 26 | 50 |
| rel-stack | users | WebsiteUrl | `text_embedded` | 255,360 | 88.94% | 27,592 | 26 | 48 |
| rel-trial | outcome_analyses | dispersion_type | `categorical` | 225,846 | 81.11% | 3 | 26 | 26 |
| rel-trial | outcomes | time_frame | `text_embedded` | 411,933 | 0.01% | 117,762 | 26 | 143 |
| rel-trial | sponsors | name | `text_embedded` | 53,241 | 0.0% | 53,241 | 25 | 62 |
| rel-trial | studies | source | `text_embedded` | 249,730 | 0.0% | 17,308 | 25 | 50 |
| rel-avito | AdsInfo | Title | `text_embedded` | 5,960,558 | 0.0% | 3,246,389 | 23 | 47 |
| rel-ratebeer | brewers | created_at | `text_embedded` | 50,013 | 0.0% | 49,998 | 23 | 23 |
| rel-ratebeer | brewers | email | `text_embedded` | 50,013 | 41.08% | 29,341 | 23 | 32 |
| rel-ratebeer | users | beer_first_rating | `timestamp` | 218,680 | 8.04% | 201,071 | 23 | 23 |
| rel-ratebeer | users | beer_last_rating | `timestamp` | 218,680 | 8.04% | 201,068 | 23 | 23 |
| rel-ratebeer | users | place_first_rating | `text_embedded` | 218,680 | 87.46% | 27,427 | 23 | 23 |
| rel-ratebeer | users | place_last_rating | `timestamp` | 218,680 | 87.46% | 27,429 | 23 | 23 |
| rel-ratebeer | places | events | `text_embedded` | 86,061 | 97.95% | 1,383 | 22 | 49 |
| rel-trial | eligibilities | sampling_method | `categorical` | 249,730 | 80.29% | 2 | 22 | 22 |
| rel-trial | outcome_analyses | param_type | `text_embedded` | 225,846 | 32.51% | 4,750 | 21 | 34 |
| rel-f1 | circuits | name | `text_embedded` | 77 | 0.0% | 77 | 20 | 30 |
| rel-ratebeer | beer_styles | name | `text_embedded` | 157 | 0.0% | 157 | 20 | 36 |
| rel-ratebeer | places | food_details | `text_embedded` | 86,061 | 98.86% | 828 | 20 | 48 |
| rel-trial | outcome_analyses | non_inferiority_type | `text_embedded` | 225,846 | 0.0% | 8 | 20 | 29 |
| rel-amazon | review | summary | `text_embedded` | 12,644,508 | 0.01% | 6,780,662 | 19 | 63 |
| rel-ratebeer | brewers | name | `text_embedded` | 50,013 | 0.0% | 49,953 | 19 | 38 |
| rel-ratebeer | brewers | name_plain | `text_embedded` | 50,013 | 0.0% | 49,928 | 19 | 34 |
| rel-ratebeer | brewers | opened_at | `timestamp` | 50,013 | 0.0% | 15,917 | 19 | 19 |
| rel-ratebeer | brewers | updated_at | `timestamp` | 50,013 | 5.02% | 47,438 | 19 | 19 |
| rel-ratebeer | places | created_at | `text_embedded` | 86,061 | 0.0% | 85,954 | 19 | 23 |
| rel-ratebeer | places | name | `text_embedded` | 86,061 | 0.0% | 82,336 | 19 | 38 |
| rel-ratebeer | places | name_plain | `text_embedded` | 86,061 | 0.42% | 81,874 | 19 | 36 |
| rel-ratebeer | places | updated_at | `timestamp` | 86,061 | 16.35% | 71,886 | 19 | 19 |
| rel-trial | conditions | mesh_term | `text_embedded` | 3,973 | 0.0% | 3,973 | 19 | 34 |
| rel-trial | designs | intervention_model | `categorical` | 249,093 | 20.5% | 5 | 19 | 23 |
| rel-f1 | races | name | `text_embedded` | 820 | 0.0% | 38 | 18 | 24 |
| rel-hm | article | product_group_name | `text_embedded` | 105,542 | 0.0% | 19 | 18 | 18 |
| rel-ratebeer | brewers | address | `text_embedded` | 50,013 | 10.53% | 43,752 | 18 | 40 |
| rel-ratebeer | places | staff | `text_embedded` | 86,061 | 94.71% | 2,699 | 18 | 46 |
| rel-trial | drop_withdrawals | reason | `text_embedded` | 381,199 | 0.0% | 22,089 | 18 | 35 |
| rel-trial | outcomes | dispersion_type | `text_embedded` | 411,933 | 39.08% | 35 | 18 | 23 |
| rel-ratebeer | places | address | `text_embedded` | 86,061 | 0.01% | 82,937 | 17 | 36 |
| rel-ratebeer | places | facebook | `text_embedded` | 86,061 | 49.99% | 41,510 | 17 | 51 |
| rel-trial | designs | masking | `categorical` | 249,093 | 20.38% | 5 | 17 | 17 |
| rel-arxiv | papers | arXiv_Code | `text_embedded` | 193,696 | 0.0% | 193,696 | 16 | 16 |
| rel-event | users | location | `text_embedded` | 37,143 | 14.53% | 2,705 | 16 | 33 |
| rel-hm | article | section_name | `text_embedded` | 105,542 | 0.0% | 56 | 16 | 29 |
| rel-ratebeer | brewers | facebook | `text_embedded` | 50,013 | 38.84% | 30,498 | 16 | 45 |
| rel-ratebeer | places | music | `text_embedded` | 86,061 | 97.53% | 1,469 | 16 | 46 |
| rel-ratebeer | places | seating | `text_embedded` | 86,061 | 99.06% | 597 | 16 | 47 |
| rel-ratebeer | places | twitter | `text_embedded` | 86,061 | 81.98% | 14,563 | 16 | 38 |
| rel-trial | studies | biospec_retention | `categorical` | 249,730 | 95.96% | 3 | 16 | 19 |
| rel-hm | article | prod_name | `text_embedded` | 105,542 | 0.0% | 45,875 | 15 | 25 |
| rel-stack | users | Location | `text_embedded` | 255,360 | 72.13% | 11,513 | 15 | 30 |
| rel-trial | outcome_analyses | method | `text_embedded` | 225,846 | 13.66% | 3,339 | 15 | 32 |
| rel-ratebeer | brewers | twitter | `text_embedded` | 50,013 | 78.96% | 10,493 | 14 | 26 |
| rel-trial | studies | study_type | `categorical` | 249,730 | 0.0% | 4 | 14 | 14 |
| rel-arxiv | authors | Name | `text_embedded` | 143,691 | 0.0% | 138,982 | 13 | 20 |
| rel-event | events | country | `text_embedded` | 2,459,811 | 47.12% | 202 | 13 | 13 |
| rel-hm | article | department_name | `text_embedded` | 105,542 | 0.0% | 250 | 13 | 22 |
| rel-ratebeer | beer_upcs | upc | `text_embedded` | 249,348 | 0.0% | 219,543 | 13 | 13 |
| rel-trial | drop_withdrawals | period | `text_embedded` | 381,199 | 0.0% | 7,039 | 13 | 37 |
| rel-trial | studies | phase | `text_embedded` | 249,730 | 20.07% | 8 | 13 | 15 |
| rel-ratebeer | places | noise | `text_embedded` | 86,061 | 98.98% | 561 | 12 | 47 |
| rel-ratebeer | places | parking | `text_embedded` | 86,061 | 94.09% | 2,658 | 12 | 46 |
| rel-ratebeer | places | phone | `text_embedded` | 86,061 | 5.15% | 78,430 | 12 | 22 |
| rel-stack | comments | ContentLicense | `categorical` | 623,967 | 0.0% | 3 | 12 | 12 |
| rel-stack | postHistory | ContentLicense | `categorical` | 1,175,368 | 9.46% | 3 | 12 | 12 |
| rel-stack | posts | ContentLicense | `categorical` | 333,893 | 0.0% | 3 | 12 | 12 |
| rel-trial | outcomes | units | `text_embedded` | 411,933 | 6.34% | 32,452 | 12 | 29 |
| rel-amazon | customer | customer_name | `text_embedded` | 1,850,193 | 0.0% | 1,216,669 | 11 | 18 |
| rel-hm | article | garment_group_name | `categorical` | 105,542 | 0.0% | 21 | 11 | 17 |
| rel-trial | designs | time_perspective | `categorical` | 249,093 | 80.26% | 4 | 11 | 15 |
| rel-trial | interventions | mesh_term | `text_embedded` | 3,462 | 0.0% | 3,462 | 11 | 36 |
| rel-hm | article | index_group_name | `categorical` | 105,542 | 0.0% | 5 | 10 | 13 |
| rel-hm | article | index_name | `categorical` | 105,542 | 0.0% | 10 | 10 | 22 |
| rel-ratebeer | beer_styles | srm_range | `text_embedded` | 157 | 33.12% | 13 | 10 | 10 |
| rel-ratebeer | brewers | out_of_business_date | `text_embedded` | 50,013 | 88.07% | 1,780 | 10 | 19 |
| rel-ratebeer | place_types | name | `text_embedded` | 8 | 0.0% | 8 | 10 | 14 |
| rel-ratebeer | users | user_type | `categorical` | 218,680 | 0.0% | 4 | 10 | 11 |
| rel-salt | salesdocumentitem | PRODUCT | `text_embedded` | 1,916,685 | 0.0% | 164,358 | 10 | 10 |
| rel-trial | designs | allocation | `categorical` | 249,093 | 37.4% | 2 | 10 | 14 |
| rel-ratebeer | brewers | city | `text_embedded` | 50,013 | 1.48% | 24,002 | 9 | 20 |
| rel-ratebeer | places | rating_text | `text_embedded` | 86,061 | 98.75% | 4 | 9 | 9 |
| rel-stack | badges | Name | `text_embedded` | 463,463 | 0.0% | 327 | 9 | 16 |
| rel-stack | comments | UserDisplayName | `text_embedded` | 623,967 | 98.13% | 2,221 | 9 | 10 |
| rel-stack | postHistory | UserDisplayName | `text_embedded` | 1,175,368 | 97.85% | 3,060 | 9 | 12 |
| rel-stack | posts | OwnerDisplayName | `text_embedded` | 333,893 | 97.44% | 4,530 | 9 | 14 |
| rel-stack | users | DisplayName | `text_embedded` | 255,360 | 0.01% | 218,049 | 9 | 17 |
| rel-trial | designs | primary_purpose | `categorical` | 249,093 | 22.01% | 10 | 9 | 15 |
| rel-trial | outcomes | outcome_type | `text_embedded` | 411,933 | 0.0% | 4 | 9 | 9 |
| rel-avito | SearchInfo | SearchQuery | `text_embedded` | 1,987,156 | 84.66% | 13,209 | 8 | 19 |
| rel-event | events | city | `text_embedded` | 2,459,811 | 47.93% | 28,764 | 8 | 14 |
| rel-f1 | circuits | location | `text_embedded` | 77 | 0.0% | 75 | 8 | 14 |
| rel-f1 | races | time | `timestamp` | 820 | 0.0% | 16 | 8 | 8 |
| rel-ratebeer | brewers | phone | `text_embedded` | 50,013 | 29.59% | 34,429 | 8 | 14 |
| rel-ratebeer | countries | name | `text_embedded` | 251 | 0.0% | 251 | 8 | 18 |
| rel-ratebeer | places | city | `text_embedded` | 86,061 | 0.0% | 18,904 | 8 | 16 |
| rel-ratebeer | places | city_plain | `text_embedded` | 86,061 | 0.42% | 18,374 | 8 | 16 |
| rel-trial | eligibilities | maximum_age | `text_embedded` | 249,730 | 46.92% | 434 | 8 | 8 |
| rel-trial | eligibilities | minimum_age | `text_embedded` | 249,730 | 6.28% | 288 | 8 | 8 |
| rel-trial | facilities | city | `text_embedded` | 453,233 | 0.0% | 28,165 | 8 | 14 |
| rel-trial | facilities | state | `text_embedded` | 453,233 | 50.15% | 7,722 | 8 | 15 |
| rel-trial | outcomes | units_analyzed | `text_embedded` | 411,933 | 98.06% | 1,624 | 8 | 28 |
| rel-event | event_attendees | status | `categorical` | 8,430,002 | 0.0% | 4 | 7 | 7 |
| rel-f1 | circuits | circuitRef | `text_embedded` | 77 | 0.0% | 77 | 7 | 12 |
| rel-f1 | constructors | constructorRef | `text_embedded` | 211 | 0.0% | 211 | 7 | 14 |
| rel-f1 | constructors | name | `text_embedded` | 211 | 0.0% | 211 | 7 | 15 |
| rel-f1 | constructors | nationality | `text_embedded` | 211 | 0.0% | 24 | 7 | 8 |
| rel-f1 | drivers | driverRef | `text_embedded` | 857 | 0.0% | 857 | 7 | 12 |
| rel-f1 | drivers | nationality | `text_embedded` | 857 | 0.0% | 42 | 7 | 10 |
| rel-f1 | drivers | surname | `text_embedded` | 857 | 0.0% | 798 | 7 | 10 |
| rel-hm | article | product_type_name | `text_embedded` | 105,542 | 0.0% | 131 | 7 | 16 |
| rel-trial | facilities | country | `text_embedded` | 453,233 | 0.0% | 210 | 7 | 14 |
| rel-trial | outcome_analyses | ci_n_sides | `categorical` | 225,846 | 33.32% | 2 | 7 | 7 |
| rel-trial | sponsors | agency_class | `text_embedded` | 53,241 | 0.0% | 9 | 7 | 8 |
| rel-trial | studies | acronym | `text_embedded` | 249,730 | 73.87% | 53,087 | 7 | 12 |
| rel-trial | studies | baseline_type_units_analyzed | `text_embedded` | 249,730 | 99.88% | 175 | 7 | 23 |
| rel-trial | studies | target_duration | `text_embedded` | 249,730 | 98.58% | 123 | 7 | 9 |
| rel-f1 | circuits | country | `text_embedded` | 77 | 0.0% | 35 | 6 | 11 |
| rel-hm | article | colour_group_name | `text_embedded` | 105,542 | 0.0% | 50 | 6 | 14 |
| rel-hm | customer | club_member_status | `categorical` | 1,371,980 | 0.44% | 3 | 6 | 10 |
| rel-ratebeer | beers | admin_note | `text_embedded` | 751,524 | 18.37% | 4,365 | 6 | 6 |
| rel-ratebeer | brewers | admin_note | `text_embedded` | 50,013 | 67.82% | 813 | 6 | 12 |
| rel-ratebeer | countries | continent | `categorical` | 251 | 0.0% | 6 | 6 | 13 |
| rel-ratebeer | places | comments | `categorical` | 86,061 | 14.74% | 32 | 6 | 6 |
| rel-salt | salesdocumentitem | SALESDOCUMENTITEM | `text_embedded` | 1,916,685 | 0.0% | 674 | 6 | 6 |
| rel-trial | designs | observational_model | `text_embedded` | 249,093 | 80.96% | 9 | 6 | 12 |
| rel-trial | outcomes | param_type | `text_embedded` | 411,933 | 6.33% | 9 | 6 | 21 |
| rel-trial | reported_event_totals | event_type | `categorical` | 383,064 | 0.0% | 3 | 6 | 7 |
| rel-trial | studies | enrollment_type | `categorical` | 249,730 | 1.49% | 2 | 6 | 6 |
| rel-event | events | zip | `text_embedded` | 2,459,811 | 91.29% | 50,246 | 5 | 10 |
| rel-event | users | locale | `text_embedded` | 37,143 | 0.0% | 64 | 5 | 5 |
| rel-f1 | drivers | forename | `text_embedded` | 857 | 0.0% | 476 | 5 | 9 |
| rel-hm | article | graphical_appearance_name | `text_embedded` | 105,542 | 0.0% | 30 | 5 | 16 |
| rel-hm | article | perceived_colour_master_name | `text_embedded` | 105,542 | 0.0% | 20 | 5 | 9 |
| rel-hm | article | perceived_colour_value_name | `text_embedded` | 105,542 | 0.0% | 8 | 5 | 12 |
| rel-ratebeer | availability | postal_code | `text_embedded` | 117,424 | 8.45% | 7,291 | 5 | 8 |
| rel-ratebeer | brewers | created_by | `text_embedded` | 50,013 | 0.0% | 5,663 | 5 | 6 |
| rel-ratebeer | brewers | zip_code | `text_embedded` | 50,013 | 17.16% | 26,949 | 5 | 8 |
| rel-ratebeer | places | postal_code | `text_embedded` | 86,061 | 7.17% | 38,561 | 5 | 8 |
| rel-trial | facilities | zip | `text_embedded` | 453,233 | 22.07% | 48,347 | 5 | 8 |
| rel-trial | studies | source_class | `text_embedded` | 249,730 | 0.0% | 8 | 5 | 8 |
| rel-event | users | gender | `categorical` | 37,143 | 0.29% | 2 | 4 | 6 |
| rel-hm | customer | fashion_news_frequency | `text_embedded` | 1,371,980 | 1.17% | 3 | 4 | 9 |
| rel-salt | salesdocument | BILLINGCOMPANYCODE | `text_embedded` | 411,966 | 0.0% | 29 | 4 | 4 |
| rel-salt | salesdocument | SALESORGANIZATION | `timestamp` | 411,966 | 0.0% | 31 | 4 | 4 |
| rel-salt | salesdocumentitem | SALESDOCUMENTITEMCATEGORY | `text_embedded` | 1,916,685 | 0.0% | 20 | 4 | 4 |
| rel-trial | sponsors_studies | lead_or_collaborator | `categorical` | 391,462 | 0.0% | 2 | 4 | 12 |
| rel-ratebeer | places | phone_area_code | `text_embedded` | 86,061 | 87.68% | 720 | 3 | 3 |
| rel-salt | salesdocument | TRANSACTIONCURRENCY | `text_embedded` | 411,966 | 0.0% | 27 | 3 | 3 |
| rel-trial | eligibilities | gender | `categorical` | 249,730 | 0.11% | 3 | 3 | 6 |
| rel-event | events | state | `text_embedded` | 2,459,811 | 58.77% | 772 | 2 | 3 |
| rel-f1 | drivers | code | `text_embedded` | 857 | 0.0% | 95 | 2 | 3 |
| rel-ratebeer | beer_ratings | language | `text_embedded` | 11,847,969 | 3.96% | 82 | 2 | 2 |
| rel-ratebeer | countries | code | `text_embedded` | 251 | 0.4% | 237 | 2 | 2 |
| rel-salt | address | COUNTRY | `text_embedded` | 1,788,887 | 0.0% | 240 | 2 | 2 |
| rel-salt | salesdocument | DISTRIBUTIONCHANNEL | `categorical` | 411,966 | 0.0% | 3 | 2 | 2 |
| rel-salt | salesdocument | ORGANIZATIONDIVISION | `categorical` | 411,966 | 0.0% | 1 | 2 | 2 |
| rel-salt | salesdocument | SALESDOCUMENTTYPE | `categorical` | 411,966 | 0.0% | 11 | 2 | 4 |
| rel-trial | eligibilities | healthy_volunteers | `categorical` | 249,730 | 1.36% | 2 | 2 | 26 |
| rel-trial | studies | plan_to_share_ipd | `categorical` | 249,730 | 63.34% | 3 | 2 | 9 |
| rel-hm | article | index_code | `categorical` | 105,542 | 0.0% | 10 | 1 | 1 |
| rel-trial | designs | caregiver_masked | `categorical` | 249,093 | 87.14% | 1 | 1 | 1 |
| rel-trial | designs | investigator_masked | `categorical` | 249,093 | 77.48% | 1 | 1 | 1 |
| rel-trial | designs | outcomes_assessor_masked | `categorical` | 249,093 | 80.85% | 1 | 1 | 1 |
| rel-trial | designs | subject_masked | `categorical` | 249,093 | 72.51% | 1 | 1 | 1 |
| rel-trial | eligibilities | adult | `categorical` | 249,730 | 0.0% | 2 | 1 | 1 |
| rel-trial | eligibilities | child | `categorical` | 249,730 | 0.0% | 2 | 1 | 1 |
| rel-trial | eligibilities | gender_based | `categorical` | 249,730 | 98.17% | 1 | 1 | 1 |
| rel-trial | eligibilities | older_adult | `categorical` | 249,730 | 0.0% | 2 | 1 | 1 |
| rel-trial | outcome_analyses | p_value_modifier | `text_embedded` | 225,846 | 80.1% | 10 | 1 | 1 |
| rel-trial | studies | has_dmc | `categorical` | 249,730 | 13.7% | 2 | 1 | 1 |
| rel-trial | studies | is_fda_regulated_device | `categorical` | 249,730 | 64.39% | 2 | 1 | 1 |
| rel-trial | studies | is_fda_regulated_drug | `categorical` | 249,730 | 64.39% | 2 | 1 | 1 |
| rel-trial | studies | is_unapproved_device | `categorical` | 249,730 | 99.5% | 1 | 1 | 1 |
| rel-trial | studies | is_us_export | `categorical` | 249,730 | 94.6% | 2 | 1 | 1 |
| rel-salt | address | REGION | `text_embedded` | 1,788,887 | 0.0% | 597 | 0 | 2 |