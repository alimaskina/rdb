"""Task-specific regex semantic concepts for RelBench node tasks.

Each spec defines:
  - where text lives (source table + columns)
  - how rows link to the prediction entity (group key)
  - regex concepts tuned to the target semantics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SemanticTaskSpec:
    dataset: str
    task: str
    source_table: str
    text_cols: Tuple[str, ...]
    entity_table: str
    group_col: str
    concepts: Tuple[Tuple[str, str], ...]
    description: str = ""
    # Optional: aggregate source text via bridge table
    # (bridge_table, bridge_source_fkey, bridge_target_fkey, entity_fkey_on_bridge)
    join_via: Tuple[str, str, str, str] | None = None


# --- rel-amazon (book reviews) ---
_AMAZON_REVIEW = ("review", ("review_text", "summary"))

AMAZON_USER_CHURN = SemanticTaskSpec(
    "rel-amazon",
    "user-churn",
    *_AMAZON_REVIEW,
    "customer",
    "customer_id",
    (
        ("disengagement", r"disappoint|waste|return|refund|terrible|won'?t buy again|last book by"),
        ("short_complaint", r"too short|not worth|boring|couldn'?t finish|gave up"),
        ("loyalty_signal", r"love this author|every book by|always buy|fan of|collection"),
        ("series_hook", r"next book|can'?t wait|rest of the series|sequel"),
        ("gift_oneoff", r"gift for|birthday gift|present for|bought for my"),
        ("deep_reader", r"re-?read|reread|thought.?provoking|stayed with me"),
    ),
    "Customer stops reviewing → past negative/one-off language, less loyalty.",
)

AMAZON_USER_LTV = SemanticTaskSpec(
    "rel-amazon",
    "user-ltv",
    *_AMAZON_REVIEW,
    "customer",
    "customer_id",
    (
        ("premium_ok", r"worth every penny|glad i paid|expensive but worth|worth the price"),
        ("series_spend", r"next book|rest of the series|other books by|book \d"),
        ("gift_buying", r"gift for|birthday gift|bought for|present for"),
        ("bargain_hunter", r"great price|on sale|good value|bargain|cheap"),
        ("high_engagement", r"couldn'?t put|page turner|must read|highly recommend"),
        ("low_spend_tone", r"free|library|borrowed|returned|refund"),
    ),
    "Customer LTV → premium tolerance, series/franchise, gift spend.",
)

AMAZON_ITEM_CHURN = SemanticTaskSpec(
    "rel-amazon",
    "item-churn",
    *_AMAZON_REVIEW,
    "product",
    "product_id",
    (
        ("niche_oneoff", r"\bkids\b|children|year old|picture book|textbook|reference"),
        ("sustained_interest", r"next book|series|sequel|re-?read"),
        ("negative_buzz", r"don'?t buy|waste|returned|disappoint|avoid"),
        ("evergreen_praise", r"classic|timeless|still relevant|years later"),
        ("casual_fade", r"light read|beach read|once|one time|quick read"),
        ("community_pull", r"book club|discussion|recommended to|everyone should"),
    ),
    "Product gets no future reviews → niche/one-off vs sustained buzz.",
)

AMAZON_ITEM_LTV = SemanticTaskSpec(
    "rel-amazon",
    "item-ltv",
    *_AMAZON_REVIEW,
    "product",
    "product_id",
    (
        ("page_turner", r"couldn'?t put|one sitting|page turner|devoured|stay(?:ed)? up all night"),
        ("series_momentum", r"next book|can'?t wait|rest of the series|sequel|book\s*\d"),
        ("children_oneoff", r"\bkids\b|children|illustrations|year old|picture book"),
        ("anti_demand", r"don'?t buy|waste of money|returned|skip this"),
        ("must_read", r"must read|well written|highly engaging|compelling"),
        ("reference_oneoff", r"textbook|required reading|for class|syllabus"),
    ),
    "Product revenue window → demand vs one-off/reference.",
)

# --- rel-stack (SO posts / comments) ---
STACK_USER_ENGAGEMENT = SemanticTaskSpec(
    "rel-stack",
    "user-engagement",
    "posts",
    ("Title", "Body", "Tags"),
    "users",
    "OwnerUserId",
    (
        ("code_heavy", r"```|<code>|error:|stack trace|Exception|compile"),
        ("how_to_question", r"how (do|to|can)|what is the best way|any way to"),
        ("thanks_closed", r"thanks|thank you|solved|accepted answer|that worked"),
        ("opinion_debate", r"should I|best practice|vs\.|versus|which is better"),
        ("minimal_post", r"^.{0,120}$"),
        ("link_only", r"http://|https://|www\."),
    ),
    "User keeps contributing → technical depth vs drive-by posts.",
)

STACK_POST_VOTES = SemanticTaskSpec(
    "rel-stack",
    "post-votes",
    "posts",
    ("Title", "Body", "Tags"),
    "posts",
    "Id",
    (
        ("clear_question", r"\?$|how do i|how to|what is|why does"),
        ("repro_steps", r"minimal example|reproduc|MCVE|sample code|version"),
        ("subjective", r"best|favorite|opinion|recommend|should I use"),
        ("debugging", r"error|exception|fail|bug|doesn'?t work|not working"),
        ("comparison", r"vs\.|versus|compare|difference between|better than"),
        ("broad_survey", r"list of|overview|getting started|introduction to"),
    ),
    "Future upvotes → clear reproducible questions vs vague/opinion.",
)

STACK_USER_BADGE = SemanticTaskSpec(
    "rel-stack",
    "user-badge",
    "comments",
    ("Text",),
    "users",
    "UserId",
    (
        ("helpful_answer", r"try this|you can|should work|here is|solution"),
        ("clarifying", r"what do you mean|can you show|more detail|which version"),
        ("short_thanks", r"thanks|\+1|agree|correct|this"),
        ("critical", r"wrong|incorrect|misleading|doesn'?t work"),
        ("link_ref", r"http|documentation|docs\.|see also"),
        ("code_snippet", r"```|function |class |import |def "),
    ),
    "Badge via quality comments.",
)

# --- rel-hm (fashion articles) ---
HM_ITEM_SALES = SemanticTaskSpec(
    "rel-hm",
    "item-sales",
    "article",
    (
        "prod_name",
        "detail_desc",
        "product_type_name",
        "product_group_name",
        "department_name",
    ),
    "article",
    "article_id",
    (
        ("basic_essential", r"basic|essential|wardrobe staple|everyday|classic"),
        ("party_occasion", r"party|evening|occasion|cocktail|festive"),
        ("sport_active", r"sport|gym|training|running|workout|active"),
        ("premium_fabric", r"silk|cashmere|wool|leather|premium|luxury"),
        ("seasonal", r"summer|winter|spring|autumn|season"),
        ("kids_line", r"kids|child|baby|junior"),
    ),
    "Article sales → occasion/segment from catalog text.",
)

HM_USER_CHURN = SemanticTaskSpec(
    "rel-hm",
    "user-churn",
    "article",
    ("prod_name", "detail_desc", "product_group_name"),
    "customer",
    "customer_id",
    (
        ("basic_repeat", r"basic|essential|staple|everyday"),
        ("one_off_style", r"party|occasion|costume|novelty"),
        ("premium", r"premium|luxury|cashmere|silk"),
        ("sport", r"sport|active|gym"),
        ("sale_value", r"sale|discount|offer|bargain"),
        ("kids", r"kids|baby|child"),
    ),
    "Customer churn — aggregated from purchased article descriptions (via transactions).",
    join_via=("transactions", "article_id", "article_id", "customer_id"),
)

# --- rel-avito ---
AVITO_AD_CTR = SemanticTaskSpec(
    "rel-avito",
    "ad-ctr",
    "AdsInfo",
    ("Title",),
    "AdsInfo",
    "AdID",
    (
        ("price_mention", r"руб|price|\$|€|cheap|discount|sale|торг"),
        ("condition", r"new|used|б/у|excellent|mint|like new"),
        ("urgency", r"urgent|today|fast|quick|срочно"),
        ("location", r"city|region|delivery|pickup|самовывоз"),
        ("vehicle", r"car|auto|km|mile|year|model|двиг"),
        ("real_estate", r"room|apartment|house|sq\.?m|m²|квартира"),
    ),
    "Ad clicks from title cues.",
)

AVITO_USER_VISITS = SemanticTaskSpec(
    "rel-avito",
    "user-visits",
    "SearchInfo",
    ("SearchQuery",),
    "UserInfo",
    "UserID",
    (
        ("specific_query", r"\d{4}|model|brand|iphone|samsung|bmw"),
        ("broad_browse", r"cheap|free|sale|buy|shop"),
        ("local", r"near|city|region|москва|спб"),
        ("price_cap", r"under|below|max|до \d|less than"),
        ("category", r"car|phone|flat|job|work|работа"),
        ("repeat_intent", r"again|new|latest|best"),
    ),
    "User return visits from search query patterns.",
)

# --- rel-trial ---
TRIAL_STUDY_OUTCOME = SemanticTaskSpec(
    "rel-trial",
    "study-outcome",
    "studies",
    ("brief_title", "official_title", "brief_summaries", "detailed_descriptions"),
    "studies",
    "nct_id",
    (
        ("phase_3", r"phase iii|phase 3|pivotal"),
        ("placebo_control", r"placebo|randomized|double.?blind"),
        ("serious_condition", r"cancer|oncology|cardiovascular|diabetes|hiv"),
        ("rare_disease", r"rare|orphan|genetic|syndrome"),
        ("behavioral", r"behavior|lifestyle|counseling|exercise|diet"),
        ("biomarker", r"biomarker|gene|mutation|expression"),
    ),
    "Trial success from study text.",
)


TASK_SPECS: Dict[Tuple[str, str], SemanticTaskSpec] = {
    (s.dataset, s.task): s
    for s in (
        AMAZON_USER_CHURN,
        AMAZON_USER_LTV,
        AMAZON_ITEM_CHURN,
        AMAZON_ITEM_LTV,
        STACK_USER_ENGAGEMENT,
        STACK_POST_VOTES,
        STACK_USER_BADGE,
        HM_ITEM_SALES,
        HM_USER_CHURN,
        AVITO_AD_CTR,
        AVITO_USER_VISITS,
        TRIAL_STUDY_OUTCOME,
    )
}


def get_semantic_task_spec(dataset: str, task: str) -> SemanticTaskSpec:
    key = (dataset, task)
    if key not in TASK_SPECS:
        known = ", ".join(f"{d}/{t}" for d, t in sorted(TASK_SPECS))
        raise KeyError(f"No semantic_task spec for {dataset}/{task}. Known: {known}")
    return TASK_SPECS[key]
