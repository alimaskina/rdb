"""Task-specific semantic projection features for rel-amazon / item-ltv.

For each review, encode natural-language concepts with the same text encoder as
``review_text``, then add cosine-similarity scalars as numerical columns.
Original text embeddings are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import Tensor
from torch_frame import stype
from torch_frame.config.text_embedder import TextEmbedderConfig
from tqdm import tqdm

from relbench.base import Database
from text_embedder import GloveTextEmbedding, TfidfTextEmbedding, _to_text

# Natural-language concepts chosen from real review texts and item-ltv semantics.
ITEM_LTV_CONCEPTS: tuple[tuple[str, str], ...] = (
    (
        "explicit_recommendation",
        "The reviewer strongly recommends the book to other people or explicitly "
        "encourages others to read or buy it.",
    ),
    (
        "series_continuation",
        "The reviewer expresses intent to read more books by the same author, "
        "continue a series, or seek out related titles.",
    ),
    (
        "gift_purchase",
        "The reviewer mentions buying the book as a gift for someone else or "
        "describes giving it to another person.",
    ),
    (
        "reread_value",
        "The reviewer mentions having read the book multiple times, rereading it, "
        "or planning to read it again.",
    ),
    (
        "purchase_regret",
        "The reviewer expresses regret about purchasing the book, wishes they had "
        "not bought it, or advises others to skip it entirely.",
    ),
    (
        "genre_standout",
        "The reviewer compares this book favorably to others in the genre and "
        "describes it as one of the best books they have read.",
    ),
    (
        "practical_utility",
        "The reviewer describes the book as useful, helpful, informative, or "
        "essential for learning a skill or understanding a topic.",
    ),
    (
        "emotional_engagement",
        "The reviewer describes being deeply moved, crying, losing sleep because "
        "they could not stop reading, or having a powerful emotional reaction.",
    ),
)

SEMANTIC_COL_PREFIX = "sem_"


@dataclass(frozen=True)
class SemanticConcept:
    name: str
    text: str

    @property
    def col_name(self) -> str:
        return f"{SEMANTIC_COL_PREFIX}{self.name}"


def get_item_ltv_concepts() -> List[SemanticConcept]:
    return [SemanticConcept(name=n, text=t) for n, t in ITEM_LTV_CONCEPTS]


def _resolve_review_text_embedder(
    text_embedder_cfg: Union[TextEmbedderConfig, Dict[str, TextEmbedderConfig]],
) -> object:
    if isinstance(text_embedder_cfg, dict):
        if "review_text" not in text_embedder_cfg:
            raise KeyError("TF-IDF config missing review_text vectorizer")
        return text_embedder_cfg["review_text"].text_embedder
    return text_embedder_cfg.text_embedder


def _encode_texts(embedder: object, texts: List[str], *, batch_size: int = 4096) -> np.ndarray:
    if isinstance(embedder, TfidfTextEmbedding):
        vecs = embedder(texts).numpy()
    elif isinstance(embedder, GloveTextEmbedding):
        parts: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            emb = embedder(chunk).detach().cpu().numpy()
            parts.append(emb)
        vecs = np.concatenate(parts, axis=0)
    else:
        # Generic callable (e.g. zero embedder ablation).
        out = embedder(texts)
        vecs = out.detach().cpu().numpy() if isinstance(out, Tensor) else np.asarray(out)
    return vecs.astype(np.float32)


def _l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def _cosine_similarity(review_emb: np.ndarray, concept_emb: np.ndarray) -> np.ndarray:
    review_norm = _l2_normalize(review_emb)
    concept_norm = _l2_normalize(concept_emb)
    return review_norm @ concept_norm.T


def _cache_path(cache_dir: str, embedder_name: str, tfidf_max_features: int) -> Path:
    suffix = f"_{embedder_name}"
    if embedder_name == "tfidf":
        suffix += f"_f{tfidf_max_features}"
    return Path(cache_dir) / "rel-amazon" / "semantic_features" / f"review{suffix}.npz"


def apply_semantic_features(
    db: Database,
    col_to_stype_dict: dict,
    cache_dir: str,
    embedder_name: str,
    text_embedder_cfg: Union[TextEmbedderConfig, Dict[str, TextEmbedderConfig]],
    *,
    tfidf_max_features: int = 300,
    chunk_size: int = 100_000,
) -> None:
    """Add cosine-similarity features between review_text embeddings and concepts."""
    concepts = get_item_ltv_concepts()
    review_df = db.table_dict["review"].df
    n_reviews = len(review_df)
    col_names = [c.col_name for c in concepts]
    cache_path = _cache_path(cache_dir, embedder_name, tfidf_max_features)

    if cache_path.is_file():
        print(f"semantic: load cache {cache_path}", flush=True)
        data = np.load(cache_path)
        if len(data[col_names[0]]) != n_reviews:
            raise ValueError(f"semantic cache size mismatch for {cache_path}")
        for col in col_names:
            review_df[col] = data[col].astype(np.float32)
    else:
        embedder = _resolve_review_text_embedder(text_embedder_cfg)
        concept_texts = [c.text for c in concepts]
        print(
            f"semantic: encoding {len(concepts)} concepts with {embedder_name} "
            f"(review_text encoder)",
            flush=True,
        )
        concept_emb = _encode_texts(embedder, concept_texts)

        texts = [_to_text(v) for v in review_df["review_text"]]
        sim_parts: List[np.ndarray] = []
        print(f"semantic: computing cosine similarities for {n_reviews} reviews", flush=True)
        for i in tqdm(range(0, n_reviews, chunk_size), desc="semantic/review_text"):
            chunk_texts = texts[i : i + chunk_size]
            chunk_emb = _encode_texts(embedder, chunk_texts)
            sim_parts.append(_cosine_similarity(chunk_emb, concept_emb))

        sims = np.concatenate(sim_parts, axis=0)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, **{col: sims[:, j] for j, col in enumerate(col_names)})
        print(f"semantic: cached {cache_path}", flush=True)
        for j, col in enumerate(col_names):
            review_df[col] = sims[:, j].astype(np.float32)

    table_stypes = col_to_stype_dict.setdefault("review", {})
    for col in col_names:
        table_stypes[col] = stype.numerical

    print(
        f"semantic: review +{len(col_names)} cols ({', '.join(col_names)})",
        flush=True,
    )
