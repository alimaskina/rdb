# RelBench: полная статистика присвоения stype

Pipeline: `get_stype_proposal()` → `infer_df_stype()` на сэмпле до 1000 строк.

- **Датасетов:** 10
- **Колонок всего:** 747

## Глобально по stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 396 |
| `text_embedded` | 177 |
| `categorical` | 114 |
| `timestamp` | 59 |
| `multicategorical` | 1 |

## Глобально по stype (только string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 177 |
| `categorical` | 46 |
| `timestamp` | 8 |
| `multicategorical` | 1 |

## rel-amazon

Таблиц: 3, колонок: 15, string/object: 7

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 6 |
| `text_embedded` | 6 |
| `timestamp` | 1 |
| `categorical` | 1 |
| `multicategorical` | 1 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 6 |
| `multicategorical` | 1 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| review | review_time | datetime64[ns] | `timestamp` | 12,644,508 | 0.0% | 2,923 | — |
| review | customer_id | Int64 | `numerical` | 12,644,508 | 0.0% | 1,584,084 | — |
| review | product_id | Int64 | `numerical` | 12,644,508 | 0.0% | 416,125 | — |
| review | rating | float32 | `numerical` | 12,644,508 | 0.0% | 5 | — |
| review | verified | bool | `categorical` | 12,644,508 | 0.0% | 2 | — |
| review | review_text | object | `text_embedded` | 12,644,508 | 0.01% | 11,704,252 | 238 |
| review | summary | object | `text_embedded` | 12,644,508 | 0.01% | 6,780,662 | 19 |
| product | product_id | Int64 | `numerical` | 506,012 | 0.0% | 506,012 | — |
| product | category | object | `multicategorical` | 506,012 | 3.73% | -1 | 54 |
| product | brand | object | `text_embedded` | 506,012 | 0.0% | 239,719 | 32 |
| product | title | object | `text_embedded` | 506,012 | 0.0% | 494,029 | 43 |
| product | description | object | `text_embedded` | 506,012 | 7.19% | 294,738 | 339 |
| product | price | float64 | `numerical` | 506,012 | 0.0% | 8,679 | — |
| customer | customer_id | Int64 | `numerical` | 1,850,193 | 0.0% | 1,850,193 | — |
| customer | customer_name | object | `text_embedded` | 1,850,193 | 0.0% | 1,216,669 | 11 |

## rel-arxiv

Таблиц: 6, колонок: 21, string/object: 6

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 11 |
| `text_embedded` | 6 |
| `timestamp` | 4 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 6 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| papers | Paper_ID | Int64 | `numerical` | 193,696 | 0.0% | 193,696 | — |
| papers | arXiv_Code | object | `text_embedded` | 193,696 | 0.0% | 193,696 | 16 |
| papers | Title | object | `text_embedded` | 193,696 | 0.0% | 193,670 | 76 |
| papers | Abstract | object | `text_embedded` | 193,696 | 0.0% | 193,690 | 1088 |
| papers | Submission_Date | datetime64[ns] | `timestamp` | 193,696 | 0.0% | 1,827 | — |
| papers | DOI | object | `text_embedded` | 193,696 | 0.0% | 193,696 | 26 |
| papers | Primary_Category_ID | int64 | `numerical` | 193,696 | 0.0% | 53 | — |
| paperAuthors | Paper_ID | Int64 | `numerical` | 452,251 | 0.0% | 131,571 | — |
| paperAuthors | Author_ID | Int64 | `numerical` | 452,251 | 0.0% | 123,967 | — |
| paperAuthors | Submission_Date | datetime64[ns] | `timestamp` | 452,251 | 0.0% | 1,827 | — |
| authors | Author_ID | Int64 | `numerical` | 143,691 | 0.0% | 143,691 | — |
| authors | Name | object | `text_embedded` | 143,691 | 0.0% | 138,982 | 13 |
| authors | ORCID | object | `text_embedded` | 143,691 | 0.0% | 143,691 | 36 |
| categories | Category_ID | Int64 | `numerical` | 53 | 0.0% | 53 | — |
| categories | Category | int64 | `numerical` | 53 | 0.0% | 53 | — |
| paperCategories | Paper_ID | Int64 | `numerical` | 133,060 | 0.0% | 94,754 | — |
| paperCategories | Category_ID | Int64 | `numerical` | 133,060 | 0.0% | 52 | — |
| paperCategories | Submission_Date | datetime64[ns] | `timestamp` | 133,060 | 0.0% | 1,827 | — |
| citations | Paper_ID | Int64 | `numerical` | 1,223,361 | 0.0% | 152,124 | — |
| citations | References_Paper_ID | Int64 | `numerical` | 1,223,361 | 0.43% | 139,334 | — |
| citations | Submission_Date | datetime64[ns] | `timestamp` | 1,223,361 | 0.0% | 1,827 | — |

## rel-avito

Таблиц: 8, колонок: 42, string/object: 2

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 35 |
| `timestamp` | 4 |
| `text_embedded` | 2 |
| `categorical` | 1 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 2 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| Location | LocationID | Int64 | `numerical` | 3,512 | 0.0% | 3,512 | — |
| Location | Level | float64 | `numerical` | 3,512 | 0.0% | 3 | — |
| Location | RegionID | float64 | `numerical` | 3,512 | 0.03% | 84 | — |
| Location | CityID | float64 | `numerical` | 3,512 | 0.03% | 3,290 | — |
| VisitStream | UserID | Int64 | `numerical` | 5,277,861 | 0.44% | 58,570 | — |
| VisitStream | IPID | float64 | `numerical` | 5,277,861 | 0.0% | 73,698 | — |
| VisitStream | AdID | Int64 | `numerical` | 5,277,861 | 0.24% | 3,159,710 | — |
| VisitStream | ViewDate | datetime64[ns] | `timestamp` | 5,277,861 | 0.0% | 1,380,136 | — |
| AdsInfo | AdID | Int64 | `numerical` | 5,960,558 | 0.0% | 5,960,558 | — |
| AdsInfo | LocationID | Int64 | `numerical` | 5,960,558 | 0.42% | 3,363 | — |
| AdsInfo | CategoryID | Int64 | `numerical` | 5,960,558 | 0.0% | 52 | — |
| AdsInfo | Price | float64 | `numerical` | 5,960,558 | 0.0% | 65,562 | — |
| AdsInfo | Title | object | `text_embedded` | 5,960,558 | 0.0% | 3,246,389 | 23 |
| AdsInfo | IsContext | float64 | `numerical` | 5,960,558 | 0.0% | 2 | — |
| Category | CategoryID | Int64 | `numerical` | 68 | 0.0% | 68 | — |
| Category | Level | int64 | `numerical` | 68 | 0.0% | 3 | — |
| Category | ParentCategoryID | int64 | `numerical` | 68 | 0.0% | 12 | — |
| Category | SubcategoryID | int64 | `numerical` | 68 | 0.0% | 57 | — |
| SearchInfo | UserID | Int64 | `numerical` | 1,987,156 | 1.27% | 55,492 | — |
| SearchInfo | SearchID | Int64 | `numerical` | 1,987,156 | 0.0% | 1,987,156 | — |
| SearchInfo | SearchDate | datetime64[ns] | `timestamp` | 1,987,156 | 0.0% | 1,023,336 | — |
| SearchInfo | IPID | float64 | `numerical` | 1,987,156 | 0.0% | 72,399 | — |
| SearchInfo | IsUserLoggedOn | float64 | `numerical` | 1,987,156 | 0.0% | 2 | — |
| SearchInfo | SearchQuery | object | `text_embedded` | 1,987,156 | 84.66% | 13,209 | 8 |
| SearchInfo | LocationID | Int64 | `numerical` | 1,987,156 | 0.0% | 1,818 | — |
| SearchInfo | CategoryID | Int64 | `numerical` | 1,987,156 | 0.0% | 39 | — |
| UserInfo | UserID | Int64 | `numerical` | 98,250 | 0.0% | 98,250 | — |
| UserInfo | UserAgentID | float64 | `numerical` | 98,250 | 0.0% | 7,046 | — |
| UserInfo | UserAgentOSID | float64 | `numerical` | 98,250 | 0.0% | 32 | — |
| UserInfo | UserDeviceID | float64 | `numerical` | 98,250 | 0.0% | 892 | — |
| UserInfo | UserAgentFamilyID | float64 | `numerical` | 98,250 | 0.0% | 45 | — |
| PhoneRequestsStream | UserID | Int64 | `numerical` | 244,435 | 0.42% | 30,205 | — |
| PhoneRequestsStream | IPID | float64 | `numerical` | 244,435 | 0.0% | 29,574 | — |
| PhoneRequestsStream | AdID | Int64 | `numerical` | 244,435 | 0.25% | 206,748 | — |
| PhoneRequestsStream | PhoneRequestDate | datetime64[ns] | `timestamp` | 244,435 | 0.0% | 220,768 | — |
| SearchStream | SearchID | Int64 | `numerical` | 7,107,277 | 0.0% | 1,961,887 | — |
| SearchStream | AdID | Int64 | `numerical` | 7,107,277 | 0.0% | 2,036,524 | — |
| SearchStream | Position | float64 | `numerical` | 7,107,277 | 0.0% | 5 | — |
| SearchStream | ObjectType | float64 | `numerical` | 7,107,277 | 0.0% | 3 | — |
| SearchStream | HistCTR | float64 | `numerical` | 7,107,277 | 51.68% | 42,335 | — |
| SearchStream | IsClick | float64 | `categorical` | 7,107,277 | 52.3% | 2 | — |
| SearchStream | SearchDate | datetime64[ns] | `timestamp` | 7,107,277 | 0.0% | 1,017,163 | — |

## rel-event

Таблиц: 5, колонок: 131, string/object: 8

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 111 |
| `categorical` | 10 |
| `text_embedded` | 6 |
| `timestamp` | 4 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 6 |
| `categorical` | 2 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| event_attendees | Unnamed: 0 | int64 | `numerical` | 8,430,002 | 0.0% | 8,430,002 | — |
| event_attendees | event | Int64 | `numerical` | 8,430,002 | 0.0% | 17,076 | — |
| event_attendees | status | object | `categorical` | 8,430,002 | 0.0% | 4 | 7 |
| event_attendees | user_id | Int64 | `numerical` | 8,430,002 | 99.41% | 9,257 | — |
| event_attendees | start_time | datetime64[ns] | `timestamp` | 8,430,002 | 0.0% | 4,827 | — |
| user_friends | Unnamed: 0 | int64 | `numerical` | 30,386,403 | 0.0% | 30,386,403 | — |
| user_friends | user | Int64 | `numerical` | 30,386,403 | 1.3% | 37,011 | — |
| user_friends | friend | Int64 | `numerical` | 30,386,403 | 99.29% | 28,224 | — |
| events | event_id | Int64 | `numerical` | 2,459,811 | 0.0% | 2,459,811 | — |
| events | user_id | Int64 | `numerical` | 2,459,811 | 99.96% | 453 | — |
| events | start_time | datetime64[ns] | `timestamp` | 2,459,811 | 0.0% | 57,235 | — |
| events | city | object | `text_embedded` | 2,459,811 | 47.93% | 28,764 | 8 |
| events | state | object | `text_embedded` | 2,459,811 | 58.77% | 772 | 2 |
| events | zip | object | `text_embedded` | 2,459,811 | 91.29% | 50,246 | 5 |
| events | country | object | `text_embedded` | 2,459,811 | 47.12% | 202 | 13 |
| events | lat | float64 | `numerical` | 2,459,811 | 40.41% | 59,358 | — |
| events | lng | float64 | `numerical` | 2,459,811 | 40.41% | 105,398 | — |
| events | c_1 | int64 | `numerical` | 2,459,811 | 0.0% | 142 | — |
| events | c_2 | int64 | `numerical` | 2,459,811 | 0.0% | 104 | — |
| events | c_3 | int64 | `numerical` | 2,459,811 | 0.0% | 93 | — |
| events | c_4 | int64 | `numerical` | 2,459,811 | 0.0% | 73 | — |
| events | c_5 | int64 | `numerical` | 2,459,811 | 0.0% | 87 | — |
| events | c_6 | int64 | `numerical` | 2,459,811 | 0.0% | 204 | — |
| events | c_7 | int64 | `numerical` | 2,459,811 | 0.0% | 55 | — |
| events | c_8 | int64 | `numerical` | 2,459,811 | 0.0% | 60 | — |
| events | c_9 | int64 | `numerical` | 2,459,811 | 0.0% | 67 | — |
| events | c_10 | int64 | `numerical` | 2,459,811 | 0.0% | 44 | — |
| events | c_11 | int64 | `numerical` | 2,459,811 | 0.0% | 47 | — |
| events | c_12 | int64 | `numerical` | 2,459,811 | 0.0% | 54 | — |
| events | c_13 | int64 | `numerical` | 2,459,811 | 0.0% | 43 | — |
| events | c_14 | int64 | `numerical` | 2,459,811 | 0.0% | 54 | — |
| events | c_15 | int64 | `numerical` | 2,459,811 | 0.0% | 41 | — |
| events | c_16 | int64 | `numerical` | 2,459,811 | 0.0% | 44 | — |
| events | c_17 | int64 | `numerical` | 2,459,811 | 0.0% | 38 | — |
| events | c_18 | int64 | `numerical` | 2,459,811 | 0.0% | 48 | — |
| events | c_19 | int64 | `numerical` | 2,459,811 | 0.0% | 32 | — |
| events | c_20 | int64 | `numerical` | 2,459,811 | 0.0% | 46 | — |
| events | c_21 | int64 | `numerical` | 2,459,811 | 0.0% | 49 | — |
| events | c_22 | int64 | `numerical` | 2,459,811 | 0.0% | 35 | — |
| events | c_23 | int64 | `numerical` | 2,459,811 | 0.0% | 47 | — |
| events | c_24 | int64 | `numerical` | 2,459,811 | 0.0% | 20 | — |
| events | c_25 | int64 | `numerical` | 2,459,811 | 0.0% | 35 | — |
| events | c_26 | int64 | `numerical` | 2,459,811 | 0.0% | 34 | — |
| events | c_27 | int64 | `numerical` | 2,459,811 | 0.0% | 35 | — |
| events | c_28 | int64 | `numerical` | 2,459,811 | 0.0% | 33 | — |
| events | c_29 | int64 | `numerical` | 2,459,811 | 0.0% | 23 | — |
| events | c_30 | int64 | `numerical` | 2,459,811 | 0.0% | 37 | — |
| events | c_31 | int64 | `numerical` | 2,459,811 | 0.0% | 36 | — |
| events | c_32 | int64 | `numerical` | 2,459,811 | 0.0% | 60 | — |
| events | c_33 | int64 | `numerical` | 2,459,811 | 0.0% | 25 | — |
| events | c_34 | int64 | `numerical` | 2,459,811 | 0.0% | 43 | — |
| events | c_35 | int64 | `numerical` | 2,459,811 | 0.0% | 26 | — |
| events | c_36 | int64 | `numerical` | 2,459,811 | 0.0% | 46 | — |
| events | c_37 | int64 | `numerical` | 2,459,811 | 0.0% | 24 | — |
| events | c_38 | int64 | `numerical` | 2,459,811 | 0.0% | 52 | — |
| events | c_39 | int64 | `numerical` | 2,459,811 | 0.0% | 24 | — |
| events | c_40 | int64 | `numerical` | 2,459,811 | 0.0% | 32 | — |
| events | c_41 | int64 | `numerical` | 2,459,811 | 0.0% | 27 | — |
| events | c_42 | int64 | `numerical` | 2,459,811 | 0.0% | 28 | — |
| events | c_43 | int64 | `numerical` | 2,459,811 | 0.0% | 29 | — |
| events | c_44 | int64 | `numerical` | 2,459,811 | 0.0% | 46 | — |
| events | c_45 | int64 | `numerical` | 2,459,811 | 0.0% | 24 | — |
| events | c_46 | int64 | `numerical` | 2,459,811 | 0.0% | 21 | — |
| events | c_47 | int64 | `numerical` | 2,459,811 | 0.0% | 20 | — |
| events | c_48 | int64 | `numerical` | 2,459,811 | 0.0% | 53 | — |
| events | c_49 | int64 | `numerical` | 2,459,811 | 0.0% | 28 | — |
| events | c_50 | int64 | `categorical` | 2,459,811 | 0.0% | 20 | — |
| events | c_51 | int64 | `numerical` | 2,459,811 | 0.0% | 25 | — |
| events | c_52 | int64 | `numerical` | 2,459,811 | 0.0% | 44 | — |
| events | c_53 | int64 | `numerical` | 2,459,811 | 0.0% | 30 | — |
| events | c_54 | int64 | `numerical` | 2,459,811 | 0.0% | 23 | — |
| events | c_55 | int64 | `numerical` | 2,459,811 | 0.0% | 29 | — |
| events | c_56 | int64 | `numerical` | 2,459,811 | 0.0% | 25 | — |
| events | c_57 | int64 | `numerical` | 2,459,811 | 0.0% | 21 | — |
| events | c_58 | int64 | `numerical` | 2,459,811 | 0.0% | 22 | — |
| events | c_59 | int64 | `numerical` | 2,459,811 | 0.0% | 14 | — |
| events | c_60 | int64 | `numerical` | 2,459,811 | 0.0% | 26 | — |
| events | c_61 | int64 | `numerical` | 2,459,811 | 0.0% | 36 | — |
| events | c_62 | int64 | `numerical` | 2,459,811 | 0.0% | 27 | — |
| events | c_63 | int64 | `numerical` | 2,459,811 | 0.0% | 43 | — |
| events | c_64 | int64 | `numerical` | 2,459,811 | 0.0% | 25 | — |
| events | c_65 | int64 | `numerical` | 2,459,811 | 0.0% | 36 | — |
| events | c_66 | int64 | `numerical` | 2,459,811 | 0.0% | 21 | — |
| events | c_67 | int64 | `numerical` | 2,459,811 | 0.0% | 18 | — |
| events | c_68 | int64 | `numerical` | 2,459,811 | 0.0% | 15 | — |
| events | c_69 | int64 | `numerical` | 2,459,811 | 0.0% | 18 | — |
| events | c_70 | int64 | `numerical` | 2,459,811 | 0.0% | 14 | — |
| events | c_71 | int64 | `numerical` | 2,459,811 | 0.0% | 32 | — |
| events | c_72 | int64 | `numerical` | 2,459,811 | 0.0% | 16 | — |
| events | c_73 | int64 | `numerical` | 2,459,811 | 0.0% | 23 | — |
| events | c_74 | int64 | `numerical` | 2,459,811 | 0.0% | 24 | — |
| events | c_75 | int64 | `categorical` | 2,459,811 | 0.0% | 17 | — |
| events | c_76 | int64 | `numerical` | 2,459,811 | 0.0% | 34 | — |
| events | c_77 | int64 | `numerical` | 2,459,811 | 0.0% | 19 | — |
| events | c_78 | int64 | `numerical` | 2,459,811 | 0.0% | 33 | — |
| events | c_79 | int64 | `numerical` | 2,459,811 | 0.0% | 32 | — |
| events | c_80 | int64 | `numerical` | 2,459,811 | 0.0% | 23 | — |
| events | c_81 | int64 | `numerical` | 2,459,811 | 0.0% | 13 | — |
| events | c_82 | int64 | `numerical` | 2,459,811 | 0.0% | 23 | — |
| events | c_83 | int64 | `categorical` | 2,459,811 | 0.0% | 24 | — |
| events | c_84 | int64 | `numerical` | 2,459,811 | 0.0% | 21 | — |
| events | c_85 | int64 | `categorical` | 2,459,811 | 0.0% | 15 | — |
| events | c_86 | int64 | `numerical` | 2,459,811 | 0.0% | 37 | — |
| events | c_87 | int64 | `categorical` | 2,459,811 | 0.0% | 14 | — |
| events | c_88 | int64 | `numerical` | 2,459,811 | 0.0% | 29 | — |
| events | c_89 | int64 | `numerical` | 2,459,811 | 0.0% | 20 | — |
| events | c_90 | int64 | `numerical` | 2,459,811 | 0.0% | 17 | — |
| events | c_91 | int64 | `numerical` | 2,459,811 | 0.0% | 24 | — |
| events | c_92 | int64 | `numerical` | 2,459,811 | 0.0% | 19 | — |
| events | c_93 | int64 | `numerical` | 2,459,811 | 0.0% | 22 | — |
| events | c_94 | int64 | `numerical` | 2,459,811 | 0.0% | 23 | — |
| events | c_95 | int64 | `numerical` | 2,459,811 | 0.0% | 20 | — |
| events | c_96 | int64 | `numerical` | 2,459,811 | 0.0% | 29 | — |
| events | c_97 | int64 | `numerical` | 2,459,811 | 0.0% | 20 | — |
| events | c_98 | int64 | `numerical` | 2,459,811 | 0.0% | 16 | — |
| events | c_99 | int64 | `numerical` | 2,459,811 | 0.0% | 31 | — |
| events | c_100 | int64 | `numerical` | 2,459,811 | 0.0% | 21 | — |
| events | c_other | int64 | `numerical` | 2,459,811 | 0.0% | 1,028 | — |
| event_interest | user | Int64 | `numerical` | 14,978 | 0.0% | 1,979 | — |
| event_interest | event | Int64 | `numerical` | 14,978 | 5.63% | 8,119 | — |
| event_interest | invited | int64 | `categorical` | 14,978 | 0.0% | 2 | — |
| event_interest | timestamp | datetime64[ns] | `timestamp` | 14,978 | 0.0% | 4,573 | — |
| event_interest | interested | int64 | `categorical` | 14,978 | 0.0% | 2 | — |
| event_interest | not_interested | int64 | `categorical` | 14,978 | 0.0% | 2 | — |
| users | user_id | Int64 | `numerical` | 37,143 | 0.0% | 37,143 | — |
| users | locale | object | `text_embedded` | 37,143 | 0.0% | 64 | 5 |
| users | birthyear | float64 | `numerical` | 37,143 | 3.97% | 94 | — |
| users | gender | object | `categorical` | 37,143 | 0.29% | 2 | 4 |
| users | joinedAt | datetime64[ns] | `timestamp` | 37,143 | 0.0% | 37,143 | — |
| users | location | object | `text_embedded` | 37,143 | 14.53% | 2,705 | 16 |
| users | timezone | float64 | `numerical` | 37,143 | 1.06% | 52 | — |

## rel-f1

Таблиц: 9, колонок: 67, string/object: 14

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 45 |
| `text_embedded` | 13 |
| `timestamp` | 8 |
| `categorical` | 1 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 13 |
| `timestamp` | 1 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| results | resultId | Int64 | `numerical` | 20,323 | 0.0% | 20,323 | — |
| results | raceId | Int64 | `numerical` | 20,323 | 0.0% | 820 | — |
| results | driverId | Int64 | `numerical` | 20,323 | 0.0% | 806 | — |
| results | constructorId | Int64 | `numerical` | 20,323 | 0.0% | 199 | — |
| results | number | float64 | `numerical` | 20,323 | 0.03% | 128 | — |
| results | grid | int64 | `numerical` | 20,323 | 0.0% | 35 | — |
| results | position | float64 | `numerical` | 20,323 | 48.78% | 33 | — |
| results | positionOrder | int64 | `numerical` | 20,323 | 0.0% | 39 | — |
| results | points | float64 | `numerical` | 20,323 | 0.0% | 23 | — |
| results | laps | int64 | `numerical` | 20,323 | 0.0% | 172 | — |
| results | milliseconds | float64 | `numerical` | 20,323 | 78.5% | 4,340 | — |
| results | fastestLap | float64 | `numerical` | 20,323 | 89.66% | 76 | — |
| results | rank | float64 | `numerical` | 20,323 | 89.66% | 22 | — |
| results | statusId | int64 | `numerical` | 20,323 | 0.0% | 125 | — |
| results | date | datetime64[ns] | `timestamp` | 20,323 | 0.0% | 820 | — |
| races | raceId | Int64 | `numerical` | 820 | 0.0% | 820 | — |
| races | year | int64 | `categorical` | 820 | 0.0% | 60 | — |
| races | round | int64 | `numerical` | 820 | 0.0% | 19 | — |
| races | circuitId | Int64 | `numerical` | 820 | 0.0% | 66 | — |
| races | name | object | `text_embedded` | 820 | 0.0% | 38 | 18 |
| races | date | datetime64[ns] | `timestamp` | 820 | 0.0% | 820 | — |
| races | time | object | `timestamp` | 820 | 0.0% | 16 | 8 |
| constructors | constructorId | Int64 | `numerical` | 211 | 0.0% | 211 | — |
| constructors | constructorRef | object | `text_embedded` | 211 | 0.0% | 211 | 7 |
| constructors | name | object | `text_embedded` | 211 | 0.0% | 211 | 7 |
| constructors | nationality | object | `text_embedded` | 211 | 0.0% | 24 | 7 |
| circuits | circuitId | Int64 | `numerical` | 77 | 0.0% | 77 | — |
| circuits | circuitRef | object | `text_embedded` | 77 | 0.0% | 77 | 7 |
| circuits | name | object | `text_embedded` | 77 | 0.0% | 77 | 20 |
| circuits | location | object | `text_embedded` | 77 | 0.0% | 75 | 8 |
| circuits | country | object | `text_embedded` | 77 | 0.0% | 35 | 6 |
| circuits | lat | float64 | `numerical` | 77 | 0.0% | 77 | — |
| circuits | lng | float64 | `numerical` | 77 | 0.0% | 77 | — |
| circuits | alt | float64 | `numerical` | 77 | 3.9% | 65 | — |
| constructor_results | constructorResultsId | Int64 | `numerical` | 9,408 | 0.0% | 9,408 | — |
| constructor_results | raceId | Int64 | `numerical` | 9,408 | 0.0% | 757 | — |
| constructor_results | constructorId | Int64 | `numerical` | 9,408 | 0.0% | 163 | — |
| constructor_results | points | float64 | `numerical` | 9,408 | 0.0% | 24 | — |
| constructor_results | date | datetime64[ns] | `timestamp` | 9,408 | 0.0% | 757 | — |
| drivers | driverId | Int64 | `numerical` | 857 | 0.0% | 857 | — |
| drivers | driverRef | object | `text_embedded` | 857 | 0.0% | 857 | 7 |
| drivers | code | object | `text_embedded` | 857 | 0.0% | 95 | 2 |
| drivers | forename | object | `text_embedded` | 857 | 0.0% | 476 | 5 |
| drivers | surname | object | `text_embedded` | 857 | 0.0% | 798 | 7 |
| drivers | dob | datetime64[ns] | `timestamp` | 857 | 0.0% | 839 | — |
| drivers | nationality | object | `text_embedded` | 857 | 0.0% | 42 | 7 |
| standings | driverStandingsId | Int64 | `numerical` | 28,115 | 0.0% | 28,115 | — |
| standings | raceId | Int64 | `numerical` | 28,115 | 0.0% | 820 | — |
| standings | driverId | Int64 | `numerical` | 28,115 | 0.0% | 799 | — |
| standings | points | float64 | `numerical` | 28,115 | 0.0% | 182 | — |
| standings | position | int64 | `numerical` | 28,115 | 0.0% | 108 | — |
| standings | wins | int64 | `numerical` | 28,115 | 0.0% | 14 | — |
| standings | date | datetime64[ns] | `timestamp` | 28,115 | 0.0% | 820 | — |
| constructor_standings | constructorStandingsId | Int64 | `numerical` | 10,170 | 0.0% | 10,170 | — |
| constructor_standings | raceId | Int64 | `numerical` | 10,170 | 0.0% | 756 | — |
| constructor_standings | constructorId | Int64 | `numerical` | 10,170 | 0.0% | 147 | — |
| constructor_standings | points | float64 | `numerical` | 10,170 | 0.0% | 247 | — |
| constructor_standings | position | int64 | `numerical` | 10,170 | 0.0% | 22 | — |
| constructor_standings | wins | int64 | `numerical` | 10,170 | 0.0% | 16 | — |
| constructor_standings | date | datetime64[ns] | `timestamp` | 10,170 | 0.0% | 756 | — |
| qualifying | qualifyId | Int64 | `numerical` | 4,082 | 0.0% | 4,082 | — |
| qualifying | raceId | Int64 | `numerical` | 4,082 | 0.0% | 189 | — |
| qualifying | driverId | Int64 | `numerical` | 4,082 | 0.0% | 117 | — |
| qualifying | constructorId | Int64 | `numerical` | 4,082 | 0.0% | 32 | — |
| qualifying | number | int64 | `numerical` | 4,082 | 0.0% | 34 | — |
| qualifying | position | int64 | `numerical` | 4,082 | 0.0% | 28 | — |
| qualifying | date | datetime64[ns] | `timestamp` | 4,082 | 0.0% | 189 | — |

## rel-hm

Таблиц: 3, колонок: 37, string/object: 17

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 14 |
| `text_embedded` | 12 |
| `categorical` | 10 |
| `timestamp` | 1 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 12 |
| `categorical` | 5 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| transactions | t_dat | datetime64[ns] | `timestamp` | 15,187,287 | 0.0% | 374 | — |
| transactions | customer_id | Int64 | `numerical` | 15,187,287 | 0.0% | 999,345 | — |
| transactions | article_id | Int64 | `numerical` | 15,187,287 | 0.0% | 71,375 | — |
| transactions | price | float64 | `numerical` | 15,187,287 | 0.0% | 9,004 | — |
| transactions | sales_channel_id | int64 | `categorical` | 15,187,287 | 0.0% | 2 | — |
| customer | customer_id | Int64 | `numerical` | 1,371,980 | 0.0% | 1,371,980 | — |
| customer | FN | float64 | `categorical` | 1,371,980 | 65.24% | 1 | — |
| customer | Active | float64 | `categorical` | 1,371,980 | 66.15% | 1 | — |
| customer | club_member_status | object | `categorical` | 1,371,980 | 0.44% | 3 | 6 |
| customer | fashion_news_frequency | object | `text_embedded` | 1,371,980 | 1.17% | 3 | 4 |
| customer | age | float64 | `numerical` | 1,371,980 | 1.16% | 84 | — |
| customer | postal_code | object | `text_embedded` | 1,371,980 | 0.0% | 352,899 | 64 |
| article | article_id | Int64 | `numerical` | 105,542 | 0.0% | 105,542 | — |
| article | product_code | int64 | `numerical` | 105,542 | 0.0% | 47,224 | — |
| article | prod_name | object | `text_embedded` | 105,542 | 0.0% | 45,875 | 15 |
| article | product_type_no | int64 | `numerical` | 105,542 | 0.0% | 132 | — |
| article | product_type_name | object | `text_embedded` | 105,542 | 0.0% | 131 | 7 |
| article | product_group_name | object | `text_embedded` | 105,542 | 0.0% | 19 | 18 |
| article | graphical_appearance_no | int64 | `numerical` | 105,542 | 0.0% | 30 | — |
| article | graphical_appearance_name | object | `text_embedded` | 105,542 | 0.0% | 30 | 5 |
| article | colour_group_code | int64 | `numerical` | 105,542 | 0.0% | 50 | — |
| article | colour_group_name | object | `text_embedded` | 105,542 | 0.0% | 50 | 6 |
| article | perceived_colour_value_id | int64 | `numerical` | 105,542 | 0.0% | 8 | — |
| article | perceived_colour_value_name | object | `text_embedded` | 105,542 | 0.0% | 8 | 5 |
| article | perceived_colour_master_id | int64 | `numerical` | 105,542 | 0.0% | 20 | — |
| article | perceived_colour_master_name | object | `text_embedded` | 105,542 | 0.0% | 20 | 5 |
| article | department_no | int64 | `numerical` | 105,542 | 0.0% | 299 | — |
| article | department_name | object | `text_embedded` | 105,542 | 0.0% | 250 | 13 |
| article | index_code | object | `categorical` | 105,542 | 0.0% | 10 | 1 |
| article | index_name | object | `categorical` | 105,542 | 0.0% | 10 | 10 |
| article | index_group_no | int64 | `categorical` | 105,542 | 0.0% | 5 | — |
| article | index_group_name | object | `categorical` | 105,542 | 0.0% | 5 | 10 |
| article | section_no | int64 | `numerical` | 105,542 | 0.0% | 57 | — |
| article | section_name | object | `text_embedded` | 105,542 | 0.0% | 56 | 16 |
| article | garment_group_no | int64 | `categorical` | 105,542 | 0.0% | 21 | — |
| article | garment_group_name | object | `categorical` | 105,542 | 0.0% | 21 | 11 |
| article | detail_desc | object | `text_embedded` | 105,542 | 0.39% | 43,404 | 132 |

## rel-ratebeer

Таблиц: 13, колонок: 219, string/object: 68

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 92 |
| `text_embedded` | 59 |
| `categorical` | 52 |
| `timestamp` | 16 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 59 |
| `timestamp` | 6 |
| `categorical` | 3 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| favorites | favorite_id | Int64 | `numerical` | 121,769 | 0.0% | 121,769 | — |
| favorites | created_at | datetime64[ns] | `timestamp` | 121,769 | 0.0% | 121,753 | — |
| favorites | user_id | Int64 | `numerical` | 121,769 | 0.0% | 21,187 | — |
| favorites | beer_id | Int64 | `numerical` | 121,769 | 0.0% | 36,549 | — |
| favorites | list_id | int64 | `categorical` | 121,769 | 0.0% | 4 | — |
| place_types | type_id | Int64 | `numerical` | 8 | 0.0% | 8 | — |
| place_types | name | object | `text_embedded` | 8 | 0.0% | 8 | 10 |
| availability | avail_id | Int64 | `numerical` | 117,424 | 0.0% | 117,424 | — |
| availability | beer_id | Int64 | `numerical` | 117,424 | 78.44% | 16,726 | — |
| availability | place_id | Int64 | `numerical` | 117,424 | 3.52% | 10,495 | — |
| availability | postal_code | object | `text_embedded` | 117,424 | 8.45% | 7,291 | 5 |
| availability | state_id | float64 | `numerical` | 117,424 | 10.66% | 372 | — |
| availability | country_id | Int64 | `numerical` | 117,424 | 0.0% | 111 | — |
| availability | created_at | datetime64[ns] | `timestamp` | 117,424 | 0.0% | 115,096 | — |
| availability | user_id | Int64 | `numerical` | 117,424 | 4.17% | 812 | — |
| availability | is_in_bottle | bool | `categorical` | 117,424 | 0.0% | 2 | — |
| availability | is_on_tap | bool | `categorical` | 117,424 | 0.0% | 2 | — |
| availability | is_out | bool | `categorical` | 117,424 | 0.0% | 2 | — |
| beer_styles | style_id | Int64 | `numerical` | 157 | 0.0% | 157 | — |
| beer_styles | name | object | `text_embedded` | 157 | 0.0% | 157 | 20 |
| beer_styles | description | object | `text_embedded` | 157 | 0.64% | 156 | 638 |
| beer_styles | parent_style_id | int64 | `numerical` | 157 | 0.0% | 11 | — |
| beer_styles | category | int64 | `categorical` | 157 | 0.0% | 4 | — |
| beer_styles | srm_range | object | `text_embedded` | 157 | 33.12% | 13 | 10 |
| states | state_id | Int64 | `numerical` | 622 | 0.0% | 622 | — |
| states | State | object | `text_embedded` | 622 | 0.0% | 620 | 32 |
| states | country_id | Int64 | `categorical` | 622 | 0.16% | 27 | — |
| states | hasbrewer | float64 | `numerical` | 622 | 79.58% | 66 | — |
| states | msrepl_tran_version | object | `text_embedded` | 622 | 0.0% | 622 | 36 |
| brewers | brewer_id | Int64 | `numerical` | 50,013 | 0.0% | 50,013 | — |
| brewers | name | object | `text_embedded` | 50,013 | 0.0% | 49,953 | 19 |
| brewers | description | object | `text_embedded` | 50,013 | 79.21% | 9,365 | 58 |
| brewers | name_plain | object | `text_embedded` | 50,013 | 0.0% | 49,928 | 19 |
| brewers | address | object | `text_embedded` | 50,013 | 10.53% | 43,752 | 18 |
| brewers | city | object | `text_embedded` | 50,013 | 1.48% | 24,002 | 9 |
| brewers | state_id | Int64 | `numerical` | 50,013 | 0.0% | 612 | — |
| brewers | country_id | Int64 | `numerical` | 50,013 | 0.0% | 229 | — |
| brewers | zip_code | object | `text_embedded` | 50,013 | 17.16% | 26,949 | 5 |
| brewers | type_id | Int64 | `categorical` | 50,013 | 12.09% | 8 | — |
| brewers | website | object | `text_embedded` | 50,013 | 0.03% | 42,207 | 26 |
| brewers | facebook | object | `text_embedded` | 50,013 | 38.84% | 30,498 | 16 |
| brewers | twitter | object | `text_embedded` | 50,013 | 78.96% | 10,493 | 14 |
| brewers | email | object | `text_embedded` | 50,013 | 41.08% | 29,341 | 23 |
| brewers | phone | object | `text_embedded` | 50,013 | 29.59% | 34,429 | 8 |
| brewers | barrels | float64 | `numerical` | 50,013 | 0.0% | 1 | — |
| brewers | opened_at | object | `timestamp` | 50,013 | 0.0% | 15,917 | 19 |
| brewers | created_at | object | `text_embedded` | 50,013 | 0.0% | 49,998 | 23 |
| brewers | created_by | object | `text_embedded` | 50,013 | 0.0% | 5,663 | 5 |
| brewers | updated_at | object | `timestamp` | 50,013 | 5.02% | 47,438 | 19 |
| brewers | beer_jobber_id | int64 | `numerical` | 50,013 | 0.0% | 66 | — |
| brewers | has_logo | bool | `categorical` | 50,013 | 0.0% | 1 | — |
| brewers | view_count | int64 | `numerical` | 50,013 | 0.0% | 586 | — |
| brewers | score | float64 | `numerical` | 50,013 | 18.63% | 6,640 | — |
| brewers | is_out_of_business | bool | `categorical` | 50,013 | 0.0% | 1 | — |
| brewers | out_of_business_date | object | `text_embedded` | 50,013 | 88.07% | 1,780 | 10 |
| brewers | is_retired | bool | `categorical` | 50,013 | 0.0% | 2 | — |
| brewers | area_code | float64 | `numerical` | 50,013 | 49.64% | 2,611 | — |
| brewers | hours | object | `text_embedded` | 50,013 | 67.49% | 14,337 | 41 |
| brewers | metro_id | int64 | `numerical` | 50,013 | 0.0% | 68 | — |
| brewers | region_id | int64 | `numerical` | 50,013 | 0.0% | 793 | — |
| brewers | admin_note | object | `text_embedded` | 50,013 | 67.82% | 813 | 6 |
| brewers | msrepl_tran_version | object | `text_embedded` | 50,013 | 0.0% | 50,012 | 36 |
| brewers | updated_by | float64 | `numerical` | 50,013 | 32.07% | 902 | — |
| place_ratings | rating_id | Int64 | `numerical` | 343,179 | 0.0% | 343,179 | — |
| place_ratings | user_id | Int64 | `numerical` | 343,179 | 0.0% | 27,282 | — |
| place_ratings | place_id | Int64 | `numerical` | 343,179 | 5.54% | 55,218 | — |
| place_ratings | ambiance | int64 | `categorical` | 343,179 | 0.0% | 5 | — |
| place_ratings | service | int64 | `categorical` | 343,179 | 0.0% | 10 | — |
| place_ratings | selection | int64 | `numerical` | 343,179 | 0.0% | 15 | — |
| place_ratings | food | int64 | `numerical` | 343,179 | 0.0% | 11 | — |
| place_ratings | value | int64 | `numerical` | 343,179 | 0.0% | 11 | — |
| place_ratings | overall | int64 | `numerical` | 343,179 | 0.0% | 20 | — |
| place_ratings | total_score | float64 | `numerical` | 343,179 | 0.0% | 91 | — |
| place_ratings | comments | object | `text_embedded` | 343,179 | 1.13% | 320,762 | 297 |
| place_ratings | created_at | datetime64[ns] | `timestamp` | 343,179 | 0.0% | 342,978 | — |
| place_ratings | updated_at | datetime64[ns] | `timestamp` | 343,179 | 75.41% | 84,389 | — |
| countries | country_id | Int64 | `numerical` | 251 | 0.0% | 251 | — |
| countries | name | object | `text_embedded` | 251 | 0.0% | 251 | 8 |
| countries | code | object | `text_embedded` | 251 | 0.4% | 237 | 2 |
| countries | continent | object | `categorical` | 251 | 0.0% | 6 | 6 |
| countries | has_brewer | bool | `categorical` | 251 | 0.0% | 2 | — |
| beers | beer_id | Int64 | `numerical` | 751,524 | 0.0% | 751,524 | — |
| beers | name | object | `text_embedded` | 751,524 | 0.0% | 751,191 | 26 |
| beers | name_plain | object | `text_embedded` | 751,524 | 0.0% | 751,320 | 26 |
| beers | brewer_id | Int64 | `numerical` | 751,524 | 0.0% | 36,874 | — |
| beers | style_id | Int64 | `numerical` | 751,524 | 0.0% | 147 | — |
| beers | alcohol_pct | float64 | `numerical` | 751,524 | 0.28% | 1,134 | — |
| beers | ibu | float64 | `numerical` | 751,524 | 67.63% | 266 | — |
| beers | is_seasonal | bool | `categorical` | 751,524 | 0.0% | 2 | — |
| beers | description | object | `text_embedded` | 751,524 | 30.62% | 476,428 | 137 |
| beers | created_at | datetime64[ns] | `timestamp` | 751,524 | 0.0% | 750,530 | — |
| beers | created_by | float64 | `numerical` | 751,524 | 0.0% | 10,674 | — |
| beers | view_count | int64 | `numerical` | 751,524 | 0.0% | 882 | — |
| beers | avg_rating | float64 | `numerical` | 751,524 | 2.21% | 60,365 | — |
| beers | rating_count | int64 | `numerical` | 751,524 | 0.0% | 1,588 | — |
| beers | Unrateable | float64 | `numerical` | 751,524 | 0.01% | 2 | — |
| beers | is_one_off | bool | `categorical` | 751,524 | 0.0% | 2 | — |
| beers | is_alias | bool | `categorical` | 751,524 | 0.0% | 2 | — |
| beers | real_avg_rating | float64 | `numerical` | 751,524 | 9.02% | 36,760 | — |
| beers | is_verified | bool | `categorical` | 751,524 | 0.0% | 2 | — |
| beers | is_retired | bool | `categorical` | 751,524 | 0.0% | 1 | — |
| beers | rating_std_dev | float64 | `numerical` | 751,524 | 90.34% | 3,367 | — |
| beers | overall_percentile | float64 | `numerical` | 751,524 | 71.18% | 1,983 | — |
| beers | style_percentile | float64 | `numerical` | 751,524 | 71.18% | 2,042 | — |
| beers | tags | object | `text_embedded` | 751,524 | 29.18% | 302,132 | 431 |
| beers | last_9m_avg | float64 | `numerical` | 751,524 | 88.0% | 4,457 | — |
| beers | last_9m_count | int64 | `numerical` | 751,524 | 0.0% | 88 | — |
| beers | updated_by | float64 | `numerical` | 751,524 | 26.64% | 1,154 | — |
| beers | updated_at | datetime64[ns] | `timestamp` | 751,524 | 22.57% | 581,033 | — |
| beers | admin_note | object | `text_embedded` | 751,524 | 18.37% | 4,365 | 6 |
| beers | has_pic | bool | `categorical` | 751,524 | 0.0% | 2 | — |
| beers | straight_avg_rating | float64 | `numerical` | 751,524 | 10.49% | 61,172 | — |
| beers | straight_rating_count | int64 | `numerical` | 751,524 | 0.0% | 1,817 | — |
| beers | year4_avg | float64 | `numerical` | 751,524 | 40.05% | 23,591 | — |
| beers | year4_overall | float64 | `numerical` | 751,524 | 90.75% | 10,000 | — |
| beers | year4_style | float64 | `numerical` | 751,524 | 91.04% | 48,283 | — |
| beers | year4_count | int64 | `numerical` | 751,524 | 0.0% | 475 | — |
| beer_upcs | upc | object | `text_embedded` | 249,348 | 0.0% | 219,543 | 13 |
| beer_upcs | beer_id | Int64 | `numerical` | 249,348 | 35.59% | 124,507 | — |
| beer_upcs | user_id | float64 | `numerical` | 249,348 | 3.57% | 10,619 | — |
| beer_ratings | rating_id | Int64 | `numerical` | 11,847,969 | 0.0% | 11,847,969 | — |
| beer_ratings | user_id | Int64 | `numerical` | 11,847,969 | 0.0% | 200,884 | — |
| beer_ratings | beer_id | Int64 | `numerical` | 11,847,969 | 0.12% | 664,422 | — |
| beer_ratings | aroma | int64 | `numerical` | 11,847,969 | 0.0% | 11 | — |
| beer_ratings | flavor | int64 | `numerical` | 11,847,969 | 0.0% | 11 | — |
| beer_ratings | mouthfeel | int64 | `categorical` | 11,847,969 | 0.0% | 6 | — |
| beer_ratings | appearance | int64 | `categorical` | 11,847,969 | 0.0% | 6 | — |
| beer_ratings | overall | int64 | `numerical` | 11,847,969 | 0.0% | 21 | — |
| beer_ratings | total_score | float64 | `numerical` | 11,847,969 | 0.0% | 75 | — |
| beer_ratings | comments | object | `text_embedded` | 11,847,969 | 0.09% | 10,210,802 | 212 |
| beer_ratings | created_at | datetime64[ns] | `timestamp` | 11,847,969 | 0.0% | 11,828,331 | — |
| beer_ratings | updated_at | datetime64[ns] | `timestamp` | 11,847,969 | 84.15% | 1,875,558 | — |
| beer_ratings | description_score | float64 | `numerical` | 11,847,969 | 22.18% | 9,220 | — |
| beer_ratings | language | object | `text_embedded` | 11,847,969 | 3.96% | 82 | 2 |
| places | place_id | Int64 | `numerical` | 86,061 | 0.0% | 86,061 | — |
| places | name | object | `text_embedded` | 86,061 | 0.0% | 82,336 | 19 |
| places | name_plain | object | `text_embedded` | 86,061 | 0.42% | 81,874 | 19 |
| places | description | object | `text_embedded` | 86,061 | 93.05% | 4,776 | 36 |
| places | type_id | Int64 | `categorical` | 86,061 | 0.01% | 8 | — |
| places | address | object | `text_embedded` | 86,061 | 0.01% | 82,937 | 17 |
| places | city | object | `text_embedded` | 86,061 | 0.0% | 18,904 | 8 |
| places | city_plain | object | `text_embedded` | 86,061 | 0.42% | 18,374 | 8 |
| places | state_id | Int64 | `numerical` | 86,061 | 0.0% | 583 | — |
| places | country_id | Int64 | `numerical` | 86,061 | 0.0% | 205 | — |
| places | postal_code | object | `text_embedded` | 86,061 | 7.17% | 38,561 | 5 |
| places | phone | object | `text_embedded` | 86,061 | 5.15% | 78,430 | 12 |
| places | website | object | `text_embedded` | 86,061 | 23.96% | 61,222 | 29 |
| places | facebook | object | `text_embedded` | 86,061 | 49.99% | 41,510 | 17 |
| places | twitter | object | `text_embedded` | 86,061 | 81.98% | 14,563 | 16 |
| places | rating_text | object | `text_embedded` | 86,061 | 98.75% | 4 | 9 |
| places | has_taps | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_bottles | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_wifi | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_togo | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_singles | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_seasonals | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_real_ales | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_rare_beers | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_macros | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_glassware | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_smoking | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_cigars | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | allows_children | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | takes_reservations | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_patio | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_tv | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_games | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | scene | object | `text_embedded` | 86,061 | 94.09% | 4,594 | 28 |
| places | staff | object | `text_embedded` | 86,061 | 94.71% | 2,699 | 18 |
| places | parking | object | `text_embedded` | 86,061 | 94.09% | 2,658 | 12 |
| places | music | object | `text_embedded` | 86,061 | 97.53% | 1,469 | 16 |
| places | events | object | `text_embedded` | 86,061 | 97.95% | 1,383 | 22 |
| places | noise | object | `text_embedded` | 86,061 | 98.98% | 561 | 12 |
| places | seating | object | `text_embedded` | 86,061 | 99.06% | 597 | 16 |
| places | has_food | bool | `categorical` | 86,061 | 0.0% | 1 | — |
| places | food_details | object | `text_embedded` | 86,061 | 98.86% | 828 | 20 |
| places | comments | object | `categorical` | 86,061 | 14.74% | 32 | 6 |
| places | hours | object | `text_embedded` | 86,061 | 27.69% | 48,603 | 39 |
| places | created_by | int64 | `numerical` | 86,061 | 0.0% | 17,752 | — |
| places | updated_by | int64 | `numerical` | 86,061 | 0.0% | 5,801 | — |
| places | created_at | object | `text_embedded` | 86,061 | 0.0% | 85,954 | 19 |
| places | phone_area_code | object | `text_embedded` | 86,061 | 87.68% | 720 | 3 |
| places | has_mail_order | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_intl_shipping | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | avg_rating | float64 | `numerical` | 86,061 | 28.38% | 3,667 | — |
| places | weighted_avg | float64 | `numerical` | 86,061 | 94.63% | 1,560 | — |
| places | bay_mean | float64 | `numerical` | 86,061 | 28.38% | 1,672 | — |
| places | percentile | float64 | `numerical` | 86,061 | 28.38% | 50 | — |
| places | rating_count | int64 | `numerical` | 86,061 | 0.0% | 210 | — |
| places | valid_rating_count | int64 | `numerical` | 86,061 | 0.0% | 197 | — |
| places | updated_at | object | `timestamp` | 86,061 | 16.35% | 71,886 | 19 |
| places | is_retired | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | is_geo_override | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | latitude | float64 | `numerical` | 86,061 | 0.69% | 82,550 | — |
| places | longitude | float64 | `numerical` | 86,061 | 0.69% | 82,682 | — |
| places | has_food_menu | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_beer_menu | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_pic | bool | `categorical` | 86,061 | 0.0% | 2 | — |
| places | has_flights | bool | `categorical` | 86,061 | 0.0% | 1 | — |
| places | score | float64 | `numerical` | 86,061 | 94.96% | 4,070 | — |
| places | creator_id | int64 | `categorical` | 86,061 | 0.0% | 1 | — |
| users | user_id | Int64 | `numerical` | 218,680 | 0.0% | 218,680 | — |
| users | beer_first_rating | object | `timestamp` | 218,680 | 8.04% | 201,071 | 23 |
| users | beer_last_rating | object | `timestamp` | 218,680 | 8.04% | 201,068 | 23 |
| users | beer_rating_count | int64 | `numerical` | 218,680 | 0.0% | 2,865 | — |
| users | avg_beer_rating | float64 | `numerical` | 218,680 | 8.05% | 19,747 | — |
| users | max_beer_rating | float64 | `numerical` | 218,680 | 8.05% | 51 | — |
| users | min_beer_rating | float64 | `numerical` | 218,680 | 8.05% | 53 | — |
| users | place_first_rating | object | `text_embedded` | 218,680 | 87.46% | 27,427 | 23 |
| users | place_last_rating | object | `timestamp` | 218,680 | 87.46% | 27,429 | 23 |
| users | place_rating_count | int64 | `numerical` | 218,680 | 0.0% | 466 | — |
| users | avg_place_rating | float64 | `numerical` | 218,680 | 87.46% | 3,145 | — |
| users | max_place_rating | float64 | `numerical` | 218,680 | 87.46% | 59 | — |
| users | min_place_rating | float64 | `numerical` | 218,680 | 87.46% | 65 | — |
| users | favorite_count | int64 | `numerical` | 218,680 | 0.0% | 228 | — |
| users | created_at | datetime64[ns] | `timestamp` | 218,680 | 0.0% | 218,662 | — |
| users | updated_at | datetime64[ns] | `timestamp` | 218,680 | 0.0% | 218,657 | — |
| users | total_activity_count | int64 | `numerical` | 218,680 | 0.0% | 2,893 | — |
| users | user_type | object | `categorical` | 218,680 | 0.0% | 4 | 10 |

## rel-salt

Таблиц: 4, колонок: 31, string/object: 11

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 18 |
| `text_embedded` | 7 |
| `timestamp` | 3 |
| `categorical` | 3 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 7 |
| `categorical` | 3 |
| `timestamp` | 1 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| salesdocumentitem | SALESDOCUMENT | Int64 | `numerical` | 1,916,685 | 0.0% | 411,966 | — |
| salesdocumentitem | SALESDOCUMENTITEM | object | `text_embedded` | 1,916,685 | 0.0% | 674 | 6 |
| salesdocumentitem | PLANT | int64 | `numerical` | 1,916,685 | 0.0% | 35 | — |
| salesdocumentitem | SHIPPINGPOINT | int64 | `numerical` | 1,916,685 | 0.0% | 88 | — |
| salesdocumentitem | SALESDOCUMENTITEMCATEGORY | object | `text_embedded` | 1,916,685 | 0.0% | 20 | 4 |
| salesdocumentitem | PRODUCT | object | `text_embedded` | 1,916,685 | 0.0% | 164,358 | 10 |
| salesdocumentitem | SOLDTOPARTY | Int64 | `numerical` | 1,916,685 | 0.0% | 13,155 | — |
| salesdocumentitem | SHIPTOPARTY | Int64 | `numerical` | 1,916,685 | 0.0% | 16,115 | — |
| salesdocumentitem | BILLTOPARTY | Int64 | `numerical` | 1,916,685 | 0.0% | 13,227 | — |
| salesdocumentitem | PAYERPARTY | Int64 | `numerical` | 1,916,685 | 0.0% | 13,191 | — |
| salesdocumentitem | ITEMINCOTERMSCLASSIFICATION | int64 | `numerical` | 1,916,685 | 0.0% | 14 | — |
| salesdocumentitem | CREATIONTIMESTAMP | datetime64[ns] | `timestamp` | 1,916,685 | 0.0% | 408,481 | — |
| salesdocumentitem | ID | Int64 | `numerical` | 1,916,685 | 0.0% | 1,916,685 | — |
| address | ADDRESSID | Int64 | `numerical` | 1,788,887 | 0.0% | 1,788,887 | — |
| address | COUNTRY | object | `text_embedded` | 1,788,887 | 0.0% | 240 | 2 |
| address | REGION | object | `text_embedded` | 1,788,887 | 0.0% | 597 | 0 |
| salesdocument | SALESDOCUMENT | Int64 | `numerical` | 411,966 | 0.0% | 411,966 | — |
| salesdocument | SALESOFFICE | int64 | `numerical` | 411,966 | 0.0% | 30 | — |
| salesdocument | SALESGROUP | int64 | `numerical` | 411,966 | 0.0% | 543 | — |
| salesdocument | CUSTOMERPAYMENTTERMS | int64 | `numerical` | 411,966 | 0.0% | 156 | — |
| salesdocument | SHIPPINGCONDITION | int64 | `numerical` | 411,966 | 0.0% | 52 | — |
| salesdocument | SALESDOCUMENTTYPE | object | `categorical` | 411,966 | 0.0% | 11 | 2 |
| salesdocument | SALESORGANIZATION | object | `timestamp` | 411,966 | 0.0% | 31 | 4 |
| salesdocument | DISTRIBUTIONCHANNEL | object | `categorical` | 411,966 | 0.0% | 3 | 2 |
| salesdocument | ORGANIZATIONDIVISION | object | `categorical` | 411,966 | 0.0% | 1 | 2 |
| salesdocument | BILLINGCOMPANYCODE | object | `text_embedded` | 411,966 | 0.0% | 29 | 4 |
| salesdocument | TRANSACTIONCURRENCY | object | `text_embedded` | 411,966 | 0.0% | 27 | 3 |
| salesdocument | HEADERINCOTERMSCLASSIFICATION | int64 | `numerical` | 411,966 | 0.0% | 14 | — |
| salesdocument | CREATIONTIMESTAMP | datetime64[ns] | `timestamp` | 411,966 | 0.0% | 408,481 | — |
| customer | CUSTOMER | Int64 | `numerical` | 139,607 | 0.0% | 139,607 | — |
| customer | ADDRESSID | Int64 | `numerical` | 139,607 | 0.0% | 139,607 | — |

## rel-stack

Таблиц: 7, колонок: 50, string/object: 18

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `numerical` | 22 |
| `text_embedded` | 15 |
| `timestamp` | 7 |
| `categorical` | 6 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 15 |
| `categorical` | 3 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| postHistory | Id | Int64 | `numerical` | 1,175,368 | 0.0% | 1,175,368 | — |
| postHistory | PostId | Int64 | `numerical` | 1,175,368 | 0.0% | 333,893 | — |
| postHistory | UserId | Int64 | `numerical` | 1,175,368 | 6.41% | 84,964 | — |
| postHistory | PostHistoryTypeId | int64 | `numerical` | 1,175,368 | 0.0% | 29 | — |
| postHistory | UserDisplayName | object | `text_embedded` | 1,175,368 | 97.85% | 3,060 | 9 |
| postHistory | ContentLicense | object | `categorical` | 1,175,368 | 9.46% | 3 | 12 |
| postHistory | RevisionGUID | object | `text_embedded` | 1,175,368 | 0.0% | 778,914 | 36 |
| postHistory | Text | object | `text_embedded` | 1,175,368 | 9.78% | 960,745 | 378 |
| postHistory | Comment | object | `text_embedded` | 1,175,368 | 60.77% | 125,618 | 28 |
| postHistory | CreationDate | datetime64[ns] | `timestamp` | 1,175,368 | 0.0% | 751,743 | — |
| votes | Id | Int64 | `numerical` | 1,317,876 | 0.0% | 1,317,876 | — |
| votes | UserId | Int64 | `numerical` | 1,317,876 | 99.61% | 2,608 | — |
| votes | PostId | Int64 | `numerical` | 1,317,876 | 8.96% | 276,663 | — |
| votes | VoteTypeId | int64 | `numerical` | 1,317,876 | 0.0% | 13 | — |
| votes | CreationDate | datetime64[ns] | `timestamp` | 1,317,876 | 0.0% | 3,843 | — |
| comments | Id | Int64 | `numerical` | 623,967 | 0.0% | 623,967 | — |
| comments | PostId | Int64 | `numerical` | 623,967 | 0.0% | 187,483 | — |
| comments | UserId | Int64 | `numerical` | 623,967 | 1.87% | 53,226 | — |
| comments | ContentLicense | object | `categorical` | 623,967 | 0.0% | 3 | 12 |
| comments | UserDisplayName | object | `text_embedded` | 623,967 | 98.13% | 2,221 | 9 |
| comments | Text | object | `text_embedded` | 623,967 | 0.0% | 621,044 | 192 |
| comments | CreationDate | datetime64[ns] | `timestamp` | 623,967 | 0.0% | 623,939 | — |
| postLinks | Id | Int64 | `numerical` | 77,337 | 0.0% | 77,337 | — |
| postLinks | RelatedPostId | Int64 | `numerical` | 77,337 | 2.26% | 24,856 | — |
| postLinks | PostId | Int64 | `numerical` | 77,337 | 20.9% | 37,820 | — |
| postLinks | LinkTypeId | int64 | `categorical` | 77,337 | 0.0% | 2 | — |
| postLinks | CreationDate | datetime64[ns] | `timestamp` | 77,337 | 0.0% | 65,621 | — |
| badges | Id | Int64 | `numerical` | 463,463 | 0.0% | 463,463 | — |
| badges | UserId | Int64 | `numerical` | 463,463 | 0.0% | 141,717 | — |
| badges | Class | int64 | `categorical` | 463,463 | 0.0% | 3 | — |
| badges | Name | object | `text_embedded` | 463,463 | 0.0% | 327 | 9 |
| badges | TagBased | bool | `categorical` | 463,463 | 0.0% | 2 | — |
| badges | Date | datetime64[ns] | `timestamp` | 463,463 | 0.0% | 327,726 | — |
| users | Id | Int64 | `numerical` | 255,360 | 0.0% | 255,360 | — |
| users | AccountId | float64 | `numerical` | 255,360 | 0.0% | 255,346 | — |
| users | DisplayName | object | `text_embedded` | 255,360 | 0.01% | 218,049 | 9 |
| users | Location | object | `text_embedded` | 255,360 | 72.13% | 11,513 | 15 |
| users | WebsiteUrl | object | `text_embedded` | 255,360 | 88.94% | 27,592 | 26 |
| users | AboutMe | object | `text_embedded` | 255,360 | 80.54% | 47,460 | 96 |
| users | CreationDate | datetime64[ns] | `timestamp` | 255,360 | 0.0% | 255,356 | — |
| posts | Id | Int64 | `numerical` | 333,893 | 0.0% | 333,893 | — |
| posts | OwnerUserId | Int64 | `numerical` | 333,893 | 1.57% | 84,180 | — |
| posts | PostTypeId | int64 | `numerical` | 333,893 | 0.0% | 7 | — |
| posts | ParentId | Int64 | `numerical` | 333,893 | 49.88% | 115,363 | — |
| posts | OwnerDisplayName | object | `text_embedded` | 333,893 | 97.44% | 4,530 | 9 |
| posts | Title | object | `text_embedded` | 333,893 | 50.96% | 163,647 | 57 |
| posts | Tags | object | `text_embedded` | 333,893 | 50.96% | 106,534 | 43 |
| posts | ContentLicense | object | `categorical` | 333,893 | 0.0% | 3 | 12 |
| posts | Body | object | `text_embedded` | 333,893 | 0.15% | 333,356 | 911 |
| posts | CreationDate | datetime64[ns] | `timestamp` | 333,893 | 0.0% | 332,343 | — |

## rel-trial

Таблиц: 15, колонок: 134, string/object: 81

### Распределение stype (все колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 51 |
| `numerical` | 42 |
| `categorical` | 30 |
| `timestamp` | 11 |

### Распределение stype (string/object колонки)

| stype | count |
|-------|------:|
| `text_embedded` | 51 |
| `categorical` | 30 |

### Все колонки

| table | column | pandas dtype | stype | rows | null% | unique | med chars |
|-------|--------|--------------|-------|-----:|------:|-------:|----------:|
| facilities_studies | id | Int64 | `numerical` | 1,798,765 | 0.0% | 1,798,765 | — |
| facilities_studies | nct_id | Int64 | `numerical` | 1,798,765 | 0.0% | 227,838 | — |
| facilities_studies | facility_id | Int64 | `numerical` | 1,798,765 | 0.0% | 431,513 | — |
| facilities_studies | date | datetime64[ns] | `timestamp` | 1,798,765 | 0.0% | 5,579 | — |
| outcomes | id | Int64 | `numerical` | 411,933 | 0.0% | 411,933 | — |
| outcomes | nct_id | Int64 | `numerical` | 411,933 | 0.0% | 52,941 | — |
| outcomes | outcome_type | object | `text_embedded` | 411,933 | 0.0% | 4 | 9 |
| outcomes | title | object | `text_embedded` | 411,933 | 0.0% | 340,156 | 65 |
| outcomes | description | object | `text_embedded` | 411,933 | 8.77% | 311,350 | 265 |
| outcomes | time_frame | object | `text_embedded` | 411,933 | 0.01% | 117,762 | 26 |
| outcomes | population | object | `text_embedded` | 411,933 | 22.72% | 125,182 | 130 |
| outcomes | units | object | `text_embedded` | 411,933 | 6.34% | 32,452 | 12 |
| outcomes | units_analyzed | object | `text_embedded` | 411,933 | 98.06% | 1,624 | 8 |
| outcomes | dispersion_type | object | `text_embedded` | 411,933 | 39.08% | 35 | 18 |
| outcomes | param_type | object | `text_embedded` | 411,933 | 6.33% | 9 | 6 |
| outcomes | date | datetime64[ns] | `timestamp` | 411,933 | 0.0% | 3,755 | — |
| conditions | condition_id | Int64 | `numerical` | 3,973 | 0.0% | 3,973 | — |
| conditions | mesh_term | object | `text_embedded` | 3,973 | 0.0% | 3,973 | 19 |
| sponsors | sponsor_id | Int64 | `numerical` | 53,241 | 0.0% | 53,241 | — |
| sponsors | name | object | `text_embedded` | 53,241 | 0.0% | 53,241 | 25 |
| sponsors | agency_class | object | `text_embedded` | 53,241 | 0.0% | 9 | 7 |
| facilities | facility_id | Int64 | `numerical` | 453,233 | 0.0% | 453,233 | — |
| facilities | name | object | `text_embedded` | 453,233 | 0.0% | 453,232 | 36 |
| facilities | city | object | `text_embedded` | 453,233 | 0.0% | 28,165 | 8 |
| facilities | state | object | `text_embedded` | 453,233 | 50.15% | 7,722 | 8 |
| facilities | zip | object | `text_embedded` | 453,233 | 22.07% | 48,347 | 5 |
| facilities | country | object | `text_embedded` | 453,233 | 0.0% | 210 | 7 |
| outcome_analyses | id | Int64 | `numerical` | 225,846 | 0.0% | 225,846 | — |
| outcome_analyses | nct_id | Int64 | `numerical` | 225,846 | 0.0% | 18,222 | — |
| outcome_analyses | outcome_id | Int64 | `numerical` | 225,846 | 0.0% | 92,853 | — |
| outcome_analyses | non_inferiority_type | object | `text_embedded` | 225,846 | 0.0% | 8 | 20 |
| outcome_analyses | non_inferiority_description | object | `text_embedded` | 225,846 | 88.33% | 9,342 | 133 |
| outcome_analyses | param_type | object | `text_embedded` | 225,846 | 32.51% | 4,750 | 21 |
| outcome_analyses | param_value | float64 | `numerical` | 225,846 | 32.53% | 21,733 | — |
| outcome_analyses | dispersion_type | object | `categorical` | 225,846 | 81.11% | 3 | 26 |
| outcome_analyses | dispersion_value | float64 | `numerical` | 225,846 | 81.11% | 9,082 | — |
| outcome_analyses | p_value_modifier | object | `text_embedded` | 225,846 | 80.1% | 10 | 1 |
| outcome_analyses | p_value | float64 | `numerical` | 225,846 | 17.65% | 11,088 | — |
| outcome_analyses | ci_n_sides | object | `categorical` | 225,846 | 33.32% | 2 | 7 |
| outcome_analyses | ci_percent | float64 | `numerical` | 225,846 | 28.93% | 145 | — |
| outcome_analyses | ci_lower_limit | float64 | `numerical` | 225,846 | 36.89% | 22,367 | — |
| outcome_analyses | ci_upper_limit | float64 | `numerical` | 225,846 | 37.02% | 23,627 | — |
| outcome_analyses | ci_upper_limit_na_comment | object | `text_embedded` | 225,846 | 99.97% | 18 | 114 |
| outcome_analyses | p_value_description | object | `text_embedded` | 225,846 | 70.29% | 15,782 | 95 |
| outcome_analyses | method | object | `text_embedded` | 225,846 | 13.66% | 3,339 | 15 |
| outcome_analyses | method_description | object | `text_embedded` | 225,846 | 80.5% | 10,392 | 101 |
| outcome_analyses | estimate_description | object | `text_embedded` | 225,846 | 80.35% | 13,120 | 97 |
| outcome_analyses | groups_description | object | `text_embedded` | 225,846 | 40.24% | 60,425 | 99 |
| outcome_analyses | other_analysis_description | object | `text_embedded` | 225,846 | 99.23% | 919 | 143 |
| outcome_analyses | date | datetime64[ns] | `timestamp` | 225,846 | 0.0% | 2,784 | — |
| reported_event_totals | id | Int64 | `numerical` | 383,064 | 0.0% | 383,064 | — |
| reported_event_totals | nct_id | Int64 | `numerical` | 383,064 | 0.0% | 52,751 | — |
| reported_event_totals | event_type | object | `categorical` | 383,064 | 0.0% | 3 | 6 |
| reported_event_totals | classification | object | `categorical` | 383,064 | 0.0% | 3 | 27 |
| reported_event_totals | subjects_affected | float64 | `numerical` | 383,064 | 17.74% | 1,513 | — |
| reported_event_totals | subjects_at_risk | float64 | `numerical` | 383,064 | 18.12% | 2,570 | — |
| reported_event_totals | date | datetime64[ns] | `timestamp` | 383,064 | 0.0% | 3,752 | — |
| interventions | intervention_id | Int64 | `numerical` | 3,462 | 0.0% | 3,462 | — |
| interventions | mesh_term | object | `text_embedded` | 3,462 | 0.0% | 3,462 | 11 |
| eligibilities | id | Int64 | `numerical` | 249,730 | 0.0% | 249,730 | — |
| eligibilities | nct_id | Int64 | `numerical` | 249,730 | 0.0% | 249,730 | — |
| eligibilities | sampling_method | object | `categorical` | 249,730 | 80.29% | 2 | 22 |
| eligibilities | gender | object | `categorical` | 249,730 | 0.11% | 3 | 3 |
| eligibilities | minimum_age | object | `text_embedded` | 249,730 | 6.28% | 288 | 8 |
| eligibilities | maximum_age | object | `text_embedded` | 249,730 | 46.92% | 434 | 8 |
| eligibilities | healthy_volunteers | object | `categorical` | 249,730 | 1.36% | 2 | 2 |
| eligibilities | population | object | `text_embedded` | 249,730 | 80.29% | 47,239 | 111 |
| eligibilities | criteria | object | `text_embedded` | 249,730 | 0.01% | 247,382 | 756 |
| eligibilities | gender_description | object | `text_embedded` | 249,730 | 98.78% | 2,446 | 38 |
| eligibilities | gender_based | object | `categorical` | 249,730 | 98.17% | 1 | 1 |
| eligibilities | adult | object | `categorical` | 249,730 | 0.0% | 2 | 1 |
| eligibilities | child | object | `categorical` | 249,730 | 0.0% | 2 | 1 |
| eligibilities | older_adult | object | `categorical` | 249,730 | 0.0% | 2 | 1 |
| eligibilities | date | datetime64[ns] | `timestamp` | 249,730 | 0.0% | 5,782 | — |
| studies | nct_id | Int64 | `numerical` | 249,730 | 0.0% | 249,730 | — |
| studies | start_date | datetime64[ns] | `timestamp` | 249,730 | 0.0% | 5,782 | — |
| studies | target_duration | object | `text_embedded` | 249,730 | 98.58% | 123 | 7 |
| studies | study_type | object | `categorical` | 249,730 | 0.0% | 4 | 14 |
| studies | acronym | object | `text_embedded` | 249,730 | 73.87% | 53,087 | 7 |
| studies | baseline_population | object | `text_embedded` | 249,730 | 92.57% | 15,706 | 101 |
| studies | brief_title | object | `text_embedded` | 249,730 | 0.0% | 248,992 | 81 |
| studies | official_title | object | `text_embedded` | 249,730 | 2.04% | 243,351 | 127 |
| studies | phase | object | `text_embedded` | 249,730 | 20.07% | 8 | 13 |
| studies | enrollment | float64 | `numerical` | 249,730 | 0.52% | 6,466 | — |
| studies | enrollment_type | object | `categorical` | 249,730 | 1.49% | 2 | 6 |
| studies | source | object | `text_embedded` | 249,730 | 0.0% | 17,308 | 25 |
| studies | number_of_arms | float64 | `numerical` | 249,730 | 24.34% | 33 | — |
| studies | number_of_groups | float64 | `numerical` | 249,730 | 86.48% | 21 | — |
| studies | has_dmc | object | `categorical` | 249,730 | 13.7% | 2 | 1 |
| studies | is_fda_regulated_drug | object | `categorical` | 249,730 | 64.39% | 2 | 1 |
| studies | is_fda_regulated_device | object | `categorical` | 249,730 | 64.39% | 2 | 1 |
| studies | is_unapproved_device | object | `categorical` | 249,730 | 99.5% | 1 | 1 |
| studies | is_us_export | object | `categorical` | 249,730 | 94.6% | 2 | 1 |
| studies | biospec_retention | object | `categorical` | 249,730 | 95.96% | 3 | 16 |
| studies | biospec_description | object | `text_embedded` | 249,730 | 95.94% | 7,821 | 39 |
| studies | source_class | object | `text_embedded` | 249,730 | 0.0% | 8 | 5 |
| studies | baseline_type_units_analyzed | object | `text_embedded` | 249,730 | 99.88% | 175 | 7 |
| studies | plan_to_share_ipd | object | `categorical` | 249,730 | 63.34% | 3 | 2 |
| studies | detailed_descriptions | object | `text_embedded` | 249,730 | 34.05% | 163,477 | 1202 |
| studies | brief_summaries | object | `text_embedded` | 249,730 | 0.0% | 248,419 | 390 |
| drop_withdrawals | id | Int64 | `numerical` | 381,199 | 0.0% | 381,199 | — |
| drop_withdrawals | nct_id | Int64 | `numerical` | 381,199 | 0.0% | 32,129 | — |
| drop_withdrawals | period | object | `text_embedded` | 381,199 | 0.0% | 7,039 | 13 |
| drop_withdrawals | reason | object | `text_embedded` | 381,199 | 0.0% | 22,089 | 18 |
| drop_withdrawals | count | float64 | `numerical` | 381,199 | 0.0% | 919 | — |
| drop_withdrawals | date | datetime64[ns] | `timestamp` | 381,199 | 0.0% | 3,406 | — |
| conditions_studies | id | Int64 | `numerical` | 408,422 | 0.0% | 408,422 | — |
| conditions_studies | nct_id | Int64 | `numerical` | 408,422 | 0.0% | 203,786 | — |
| conditions_studies | condition_id | Int64 | `numerical` | 408,422 | 0.0% | 3,924 | — |
| conditions_studies | date | datetime64[ns] | `timestamp` | 408,422 | 0.0% | 5,672 | — |
| designs | id | Int64 | `numerical` | 249,093 | 0.0% | 249,093 | — |
| designs | nct_id | Int64 | `numerical` | 249,093 | 0.0% | 249,093 | — |
| designs | allocation | object | `categorical` | 249,093 | 37.4% | 2 | 10 |
| designs | intervention_model | object | `categorical` | 249,093 | 20.5% | 5 | 19 |
| designs | observational_model | object | `text_embedded` | 249,093 | 80.96% | 9 | 6 |
| designs | primary_purpose | object | `categorical` | 249,093 | 22.01% | 10 | 9 |
| designs | time_perspective | object | `categorical` | 249,093 | 80.26% | 4 | 11 |
| designs | masking | object | `categorical` | 249,093 | 20.38% | 5 | 17 |
| designs | masking_description | object | `text_embedded` | 249,093 | 95.43% | 9,874 | 118 |
| designs | intervention_model_description | object | `text_embedded` | 249,093 | 91.36% | 19,979 | 119 |
| designs | subject_masked | object | `categorical` | 249,093 | 72.51% | 1 | 1 |
| designs | caregiver_masked | object | `categorical` | 249,093 | 87.14% | 1 | 1 |
| designs | investigator_masked | object | `categorical` | 249,093 | 77.48% | 1 | 1 |
| designs | outcomes_assessor_masked | object | `categorical` | 249,093 | 80.85% | 1 | 1 |
| designs | date | datetime64[ns] | `timestamp` | 249,093 | 0.0% | 5,774 | — |
| sponsors_studies | id | Int64 | `numerical` | 391,462 | 0.0% | 391,462 | — |
| sponsors_studies | nct_id | Int64 | `numerical` | 391,462 | 0.0% | 249,730 | — |
| sponsors_studies | sponsor_id | Int64 | `numerical` | 391,462 | 0.0% | 48,796 | — |
| sponsors_studies | lead_or_collaborator | object | `categorical` | 391,462 | 0.0% | 2 | 4 |
| sponsors_studies | date | datetime64[ns] | `timestamp` | 391,462 | 0.0% | 5,782 | — |
| interventions_studies | id | Int64 | `numerical` | 171,771 | 0.0% | 171,771 | — |
| interventions_studies | nct_id | Int64 | `numerical` | 171,771 | 0.0% | 90,364 | — |
| interventions_studies | intervention_id | Int64 | `numerical` | 171,771 | 0.0% | 3,432 | — |
| interventions_studies | date | datetime64[ns] | `timestamp` | 171,771 | 0.0% | 5,041 | — |