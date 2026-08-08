from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import Tensor
from torch_frame import stype
from torch_frame.config.text_embedder import TextEmbedderConfig
from sentence_transformers import SentenceTransformer

from relbench.base import Database
from relbench.modeling.utils import remove_pkey_fkey

GLOVE_DIM = 300


@dataclass(frozen=True)
class EmbedderSpec:
    """HF sentence-transformers model + materialization settings."""

    model_id: str
    batch_size: int = 256
    truncate_dim: Optional[int] = None
    encode_prefix: Optional[str] = None
    # ruMTEB mean(task) from model cards (approximate leaderboard reference)
    rumteb_score: Optional[float] = None


# Russian / multilingual sentence embedders (sorted by quality vs size tradeoff).
RU_EMBEDDER_REGISTRY: Dict[str, EmbedderSpec] = {
    # baseline from first ablation
    "rubert": EmbedderSpec(
        "cointegrated/rubert-tiny2",
        batch_size=512,
        rumteb_score=None,
    ),
    # deepvk USER2: RuModernBERT, long context, MRL — strong open RU encoders
    "user2-small": EmbedderSpec(
        "deepvk/USER2-small",
        batch_size=512,
        rumteb_score=58.32,
    ),
    "user2-base": EmbedderSpec(
        "deepvk/USER2-base",
        batch_size=256,
        rumteb_score=61.12,
    ),
    # ai-forever FRIDA: FRED-T5 encoder, top ruMTEB (heavy, 1536-d)
    "frida": EmbedderSpec(
        "ai-forever/FRIDA",
        batch_size=128,
        rumteb_score=70.0,
    ),
    # multilingual reference (often competitive on short texts)
    "e5-small": EmbedderSpec(
        "intfloat/multilingual-e5-small",
        batch_size=512,
        encode_prefix="passage: ",
        rumteb_score=58.34,
    ),
}

BASE_EMBEDDERS = ("glove", "tfidf", "zero")
TEXT_EMBEDDER_CHOICES = list(BASE_EMBEDDERS) + list(RU_EMBEDDER_REGISTRY.keys())


def _to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    return str(value)


class GloveTextEmbedding:
    def __init__(self, device: Optional[torch.device] = None):
        self.model = SentenceTransformer(
            "sentence-transformers/average_word_embeddings_glove.6B.300d",
            device=device,
        )

    def __call__(self, sentences: List[str]) -> Tensor:
        sentences = [_to_text(s) for s in sentences]
        return self.model.encode(sentences, convert_to_tensor=True)


class SentenceTransformerTextEmbedding:
    """Generic ST wrapper for registry-backed models."""

    def __init__(self, spec: EmbedderSpec, device: Optional[torch.device] = None):
        kwargs = {}
        if spec.truncate_dim is not None:
            kwargs["truncate_dim"] = spec.truncate_dim
        self.spec = spec
        self.model = SentenceTransformer(spec.model_id, device=device, **kwargs)

    def __call__(self, sentences: List[str]) -> Tensor:
        sentences = [_to_text(s) for s in sentences]
        if self.spec.encode_prefix:
            sentences = [f"{self.spec.encode_prefix}{s}" for s in sentences]
        return self.model.encode(sentences, convert_to_tensor=True)


# Backward-compatible alias
RuBertTextEmbedding = lambda device=None: SentenceTransformerTextEmbedding(  # noqa: E731
    RU_EMBEDDER_REGISTRY["rubert"], device=device
)


class ZeroTextEmbedding:
    """Ablate text: same 300-d shape as GloVe, all zeros."""

    def __init__(self, out_dim: int = GLOVE_DIM):
        self.out_dim = out_dim

    def __call__(self, sentences: List[str]) -> Tensor:
        return torch.zeros(len(sentences), self.out_dim)


class TfidfTextEmbedding:
    def __init__(self, vectorizer: TfidfVectorizer, transform_chunk_size: int = 100_000):
        self.vectorizer = vectorizer
        self.transform_chunk_size = transform_chunk_size

    def __call__(self, sentences: List[str]) -> Tensor:
        sentences = [_to_text(s) for s in sentences]
        if not sentences:
            return torch.empty((0, self.vectorizer.max_features or 0))
        parts: List[Tensor] = []
        for i in range(0, len(sentences), self.transform_chunk_size):
            chunk = sentences[i : i + self.transform_chunk_size]
            matrix = self.vectorizer.transform(chunk)
            parts.append(torch.from_numpy(matrix.toarray()).float())
        return torch.cat(parts, dim=0)


def build_tfidf_embedder_cfg(
    db: Database,
    col_to_stype_dict: Dict[str, Dict[str, stype]],
    max_features: int = 300,
    batch_size: int | None = 256,
    fit_max_rows: int = 500_000,
) -> Dict[str, TextEmbedderConfig]:
    """Fit one TF-IDF vectorizer per text column (vocabulary is column-specific)."""
    col_to_cfg: Dict[str, TextEmbedderConfig] = {}
    for table_name, table in db.table_dict.items():
        col_to_stype = col_to_stype_dict[table_name].copy()
        remove_pkey_fkey(col_to_stype, table)
        df = table.df
        for col, col_stype in col_to_stype.items():
            if col_stype != stype.text_embedded or col in col_to_cfg:
                continue
            col_values = df[col]
            n_rows = len(col_values)
            if fit_max_rows and n_rows > fit_max_rows:
                rng = np.random.default_rng(42)
                fit_idx = rng.choice(n_rows, fit_max_rows, replace=False)
                fit_texts = [_to_text(col_values.iloc[i]) for i in fit_idx]
            else:
                fit_texts = [_to_text(v) for v in col_values]
            vectorizer = TfidfVectorizer(
                max_features=max_features,
                min_df=2,
                max_df=0.95,
                norm="l2",
                sublinear_tf=True,
            )
            vectorizer.fit(fit_texts)
            col_to_cfg[col] = TextEmbedderConfig(
                text_embedder=TfidfTextEmbedding(vectorizer),
                batch_size=batch_size,
            )
    return col_to_cfg


def get_text_embedder_cfg(
    embedder_name: str,
    db: Database,
    col_to_stype_dict: Dict[str, Dict[str, stype]],
    device: Optional[torch.device] = None,
    max_features: int = 300,
    batch_size: int = 256,
    fit_max_rows: int = 500_000,
) -> Union[TextEmbedderConfig, Dict[str, TextEmbedderConfig]]:
    if embedder_name == "glove":
        return TextEmbedderConfig(
            text_embedder=GloveTextEmbedding(device=device),
            batch_size=batch_size,
        )
    if embedder_name in RU_EMBEDDER_REGISTRY:
        spec = RU_EMBEDDER_REGISTRY[embedder_name]
        return TextEmbedderConfig(
            text_embedder=SentenceTransformerTextEmbedding(spec, device=device),
            batch_size=max(batch_size, spec.batch_size),
        )
    if embedder_name == "tfidf":
        return build_tfidf_embedder_cfg(
            db,
            col_to_stype_dict,
            max_features=max_features,
            batch_size=None,
            fit_max_rows=fit_max_rows,
        )
    if embedder_name == "zero":
        return TextEmbedderConfig(
            text_embedder=ZeroTextEmbedding(out_dim=max_features),
            batch_size=None,
        )
    raise ValueError(
        f"Unknown text embedder: {embedder_name}. "
        f"Choices: {', '.join(TEXT_EMBEDDER_CHOICES)}"
    )


def get_materialize_cache_dir(embedder_name: str) -> str:
    if embedder_name == "glove":
        return "materialized"
    if embedder_name == "rubert":
        return "materialized_rubert"
    if embedder_name in RU_EMBEDDER_REGISTRY:
        return f"materialized_{embedder_name.replace('-', '_')}"
    return f"materialized_{embedder_name}"
