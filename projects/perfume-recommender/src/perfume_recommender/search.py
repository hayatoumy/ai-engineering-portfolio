"""
Find perfumes for a request: hard filters first, then meaning-based ranking.

    filters    exact rules on the perfume facts (gender, season, notes to avoid,
               launch year, longevity...). A perfume that breaks one is never shown.
    ranking    cosine similarity between the request's "vibe" text and each card,
               plus a small boost for well-rated, much-voted perfumes.

Embeddings are local (fastembed, no API, no cost). The model is a setting:

    EMBED_MODEL    default ibm-granite/granite-embedding-small-english-r2

All 4,951 card vectors fit in one small numpy array (about 8 MB), so search is
a single matrix product. No vector database needed at this size.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

EMBEDDINGS_FILE = "card_embeddings.npz"
DEFAULT_EMBED_MODEL = "ibm-granite/granite-embedding-small-english-r2"

# Season / day-night share needed to count as "good for" it (1.0 = the top vote).
SHARE_CUTOFF = 0.6
LONGEVITY_LEVELS = {"moderate": 3.0, "long lasting": 3.5, "very long lasting": 4.3}
SILLAGE_LEVELS = {"moderate": 2.0, "heavy": 2.7, "enormous": 3.4}
# Rating boost: a Bayesian average pulls few-vote ratings toward the middle.
PRIOR_VOTES, PRIOR_RATING = 50, 3.8
RATING_WEIGHT = 0.15


class Filters(BaseModel):
    """Hard rules. Empty list or null means "no rule"."""

    genders: list[Literal["women", "men", "women and men"]] = Field(
        default_factory=list,
        description='Who it is for. "women and men" is unisex.',
    )
    seasons: list[Literal["winter", "spring", "summer", "fall"]] = Field(default_factory=list)
    time_of_day: Literal["day", "night"] | None = None
    year_min: int | None = Field(default=None, description="Earliest launch year")
    year_max: int | None = Field(default=None, description="Latest launch year")
    designers: list[str] = Field(default_factory=list, description="Brands, as the user wrote them")
    noses: list[str] = Field(default_factory=list, description="Perfumers, as the user wrote them")
    include_notes: list[str] = Field(
        default_factory=list,
        description="Notes or accords the perfume MUST have, e.g. vanilla, rose, oud",
    )
    exclude_notes: list[str] = Field(
        default_factory=list,
        description="Notes or accords it must NOT have, e.g. oud, powdery, patchouli",
    )
    min_longevity: Literal["moderate", "long lasting", "very long lasting"] | None = None
    min_sillage: Literal["moderate", "heavy", "enormous"] | None = None


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class FastEmbedder:
    """Local embeddings with fastembed (ONNX, no torch)."""

    def __init__(self, model: str | None = None) -> None:
        from fastembed import TextEmbedding

        self.name = model or os.environ.get("EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self._model = TextEmbedding(self.name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(next(iter(self._model.query_embed(text))), dtype=np.float32)


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def save_embeddings(
    data_dir: Path, perfume_ids: np.ndarray, vectors: np.ndarray, model: str
) -> None:
    np.savez(
        data_dir / EMBEDDINGS_FILE,
        perfume_ids=perfume_ids.astype(np.int64),
        vectors=_unit(vectors).astype(np.float32),
        meta=np.array(json.dumps({"model": model})),
    )


def load_embeddings(data_dir: Path) -> tuple[np.ndarray, np.ndarray, str]:
    data = np.load(data_dir / EMBEDDINGS_FILE)
    return data["perfume_ids"], data["vectors"], json.loads(str(data["meta"]))["model"]


# --------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _mentions_any(text: pd.Series, words: list[str]) -> pd.Series:
    hit = pd.Series(False, index=text.index)
    for word in words:
        hit |= text.str.contains(word.lower().strip(), regex=False)
    return hit


def filter_mask(cards: pd.DataFrame, f: Filters) -> pd.Series:
    """True for perfumes that follow every rule."""
    keep = pd.Series(True, index=cards.index)
    if f.genders:
        keep &= cards["gender"].isin(f.genders)
    for season in f.seasons:
        keep &= cards[f"season_{season}"] >= SHARE_CUTOFF
    if f.time_of_day:
        keep &= cards[f"{f.time_of_day}_share"] >= SHARE_CUTOFF
    # A year rule drops perfumes whose year is unknown (45% of them), so the
    # rule is never broken. The answer should say so.
    year = cards["launch_year"].astype("Float64")
    if f.year_min is not None:
        keep &= (year >= f.year_min).fillna(False).astype(bool)
    if f.year_max is not None:
        keep &= (year <= f.year_max).fillna(False).astype(bool)
    if f.designers:
        keep &= _mentions_any(cards["designer"].str.lower(), f.designers)
    if f.noses:
        noses = cards["noses_list"].map(lambda n: " | ".join(n).lower())
        keep &= _mentions_any(noses, f.noses)
    notes_and_accords = cards["notes_lower"] + " | " + cards["accords_lower"]
    for note in f.include_notes:
        keep &= _mentions_any(notes_and_accords, [note])
    if f.exclude_notes:
        keep &= ~_mentions_any(notes_and_accords, f.exclude_notes)
    if f.min_longevity:
        keep &= (cards["longevity"] >= LONGEVITY_LEVELS[f.min_longevity]).fillna(False)
    if f.min_sillage:
        keep &= (cards["sillage"] >= SILLAGE_LEVELS[f.min_sillage]).fillna(False)
    return keep


def broken_rules(card: pd.Series, f: Filters) -> list[str]:
    """Which rules one perfume breaks. Used by the basic checks."""
    frame = card.to_frame().T.infer_objects()
    rules = f.model_dump()
    broken = []
    for name, value in rules.items():
        if value in (None, []):
            continue
        single = Filters.model_validate({name: value})
        if not bool(filter_mask(frame, single).iloc[0]):
            broken.append(name)
    return broken


# --------------------------------------------------------------------------
# Search index
# --------------------------------------------------------------------------


class Index:
    """Cards + their vectors, ready to search."""

    def __init__(self, cards: pd.DataFrame, vectors: np.ndarray, embedder: Embedder) -> None:
        if len(cards) != len(vectors):
            raise ValueError("cards and vectors differ in length; rerun `cards build`")
        self.cards = cards.reset_index(drop=True)
        self.vectors = _unit(vectors.astype(np.float32))
        self.embedder = embedder
        self._ids = self.cards["perfume_id"].to_numpy(dtype=np.int64)
        self._votes = self.cards["rating_count"].astype(float).fillna(0).to_numpy()
        self._row = {int(pid): i for i, pid in enumerate(self._ids)}
        rating = self.cards["rating"].astype(float).fillna(PRIOR_RATING)
        votes = self.cards["rating_count"].astype(float).fillna(0)
        bayes = (rating * votes + PRIOR_RATING * PRIOR_VOTES) / (votes + PRIOR_VOTES)
        self.quality = ((bayes - bayes.min()) / (bayes.max() - bayes.min())).to_numpy()
        self._titles = (
            self.cards["perfume_name"].str.lower() + " " + self.cards["designer"].str.lower()
        ).tolist()
        self._name_words = [set(_words(n)) for n in self.cards["perfume_name"]]
        self._title_words = [set(_words(t)) for t in self._titles]

    @classmethod
    def load(cls, data_dir: Path, embedder: Embedder | None = None) -> Index:
        from perfume_recommender.cards import load_cards

        perfume_ids, vectors, model = load_embeddings(data_dir)
        embedder = embedder or FastEmbedder(model)
        if embedder.name != model:
            raise ValueError(f"embeddings were built with {model}, not {embedder.name}")
        cards = load_cards(data_dir).set_index("perfume_id").loc[perfume_ids].reset_index()
        return cls(cards, vectors, embedder)

    def card(self, perfume_id: int) -> pd.Series:
        return self.cards.iloc[self._row[perfume_id]]

    def find_perfume(self, name: str) -> int | None:
        """Best match for a perfume name the user typed, e.g. "Creed Aventus".

        First choice: titles (name + brand) that contain every word typed. Among
        those, votes divided by (1 + extra words)^2 picks the best: Aventus over
        Aventus for Her, Shalimar Eau de Parfum (7.5k votes) over Shalimar
        Cologne. Otherwise a close spelling match, or None.
        """
        words = set(_words(name))
        if not words:
            return None
        hits = [i for i, title in enumerate(self._title_words) if words <= title]
        if hits:
            best = max(
                hits, key=lambda i: self._votes[i] / (1 + len(self._name_words[i] - words)) ** 2
            )
            return int(self._ids[best])
        close = difflib.get_close_matches(name.lower().strip(), self._titles, n=1, cutoff=0.75)
        if not close:
            return None
        return int(self._ids[self._titles.index(close[0])])

    def _rank(self, sims: np.ndarray, mask: np.ndarray, exclude: set[int], n: int) -> pd.DataFrame:
        score = sims + RATING_WEIGHT * self.quality
        score = np.where(mask, score, -np.inf)
        for pid in exclude:
            score[self._row[pid]] = -np.inf
        order = np.argsort(-score)[:n]
        order = order[np.isfinite(score[order])]
        out = self.cards.iloc[order].copy()
        out["score"] = score[order]
        out["match"] = sims[order]
        return out

    def search(self, query: str, filters: Filters, n: int = 8) -> pd.DataFrame:
        """Top n perfumes that pass the filters, best first."""
        mask = filter_mask(self.cards, filters).to_numpy()
        if query.strip():
            sims = self.vectors @ _unit(self.embedder.embed_query(query))
        else:
            sims = np.zeros(len(self.cards), dtype=np.float32)
        return self._rank(sims, mask, set(), n)

    def similar_cards(self, perfume_id: int) -> np.ndarray:
        """Card similarity of every perfume to this one."""
        result: np.ndarray = self.vectors @ self.vectors[self._row[perfume_id]]
        return result

    def similar_to(
        self,
        perfume_ids: list[int],
        filters: Filters,
        ratings_similarity: pd.Series | None = None,
        n: int = 8,
    ) -> pd.DataFrame:
        """Perfumes like the given ones.

        Blends card similarity (notes, accords, reviews) with ratings similarity
        from the cosine recommender, when it is given. Perfumes with no reviews
        still get card similarity.
        """
        sims = np.mean([self.similar_cards(pid) for pid in perfume_ids], axis=0)
        if ratings_similarity is not None and not ratings_similarity.empty:
            cf = np.zeros(len(self.cards), dtype=np.float32)
            pids = ratings_similarity.index.to_numpy(dtype=np.int64)
            for pid, value in zip(pids, ratings_similarity.to_numpy(dtype=float), strict=True):
                if int(pid) in self._row:
                    cf[self._row[int(pid)]] = value
            sims = 0.5 * sims + 0.5 * cf
        mask = filter_mask(self.cards, filters).to_numpy()
        return self._rank(sims, mask, set(perfume_ids), n)
