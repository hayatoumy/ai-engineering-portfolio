"""Small fake data, a fake embedder and a fake chat model. No API calls."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
from perfume_recommender.cards import build_cards
from perfume_recommender.llm import Message
from perfume_recommender.search import Index
from pydantic import BaseModel


def _perfume(
    pid: int,
    name: str,
    designer: str,
    gender: str,
    notes: list[str],
    accords: dict[str, float],
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "perfume_id": pid,
        "perfume_name": name,
        "designer": designer,
        "gender": gender,
        "group": "Woody",
        "main_accords": json.dumps(accords),
        "top_notes": notes[:1],
        "middle_notes": notes[1:2],
        "base_notes": notes[2:],
        "all_notes": notes,
        "has_pyramid": True,
        "description": f"{name} is a perfume.",
        "launch_year": None,
        "noses": [],
        "rating": 4.0,
        "rating_count": 100,
        "winter": 10,
        "spring": 10,
        "summer": 10,
        "fall": 10,
        "day": 10,
        "night": 10,
        "longevity_poor": 0,
        "longevity_weak": 0,
        "longevity_moderate": 20,
        "longevity_long_lasting": 0,
        "longevity_very_long_lasting": 0,
        "sillage_soft": 0,
        "sillage_moderate": 20,
        "sillage_heavy": 0,
        "sillage_enormous": 0,
    }
    row.update(extra)
    return row


@pytest.fixture
def perfumes() -> pd.DataFrame:
    rows = [
        _perfume(
            1,
            "Beach Day",
            "Sun Co",
            "women and men",
            ["Lemon", "Sea Salt", "Musk"],
            {"citrus": 1.0, "fresh": 0.6},
            summer=50,
            winter=2,
            day=40,
            night=5,
        ),
        _perfume(
            2,
            "Vanilla Night",
            "Sweet House",
            "women",
            ["Vanilla", "Tonka Bean", "Amber"],
            {"vanilla": 1.0, "sweet": 0.8, "powdery": 0.4},
            winter=40,
            summer=3,
            night=30,
            day=5,
            launch_year=1995,
            longevity_very_long_lasting=40,
        ),
        _perfume(
            3,
            "Oud Royale",
            "Desert Co",
            "men",
            ["Saffron", "Rose", "Agarwood (Oud)"],
            {"oud": 1.0, "woody": 0.7},
            launch_year=2015,
            noses=["Francis Kurkdjian"],
            sillage_enormous=30,
        ),
        _perfume(
            4,
            "Cedar Walk",
            "Forest Lab",
            "women and men",
            ["Bergamot", "Cedar", "Vetiver"],
            {"woody": 1.0, "green": 0.5},
            rating=3.0,
            rating_count=5,
        ),
        _perfume(
            5,
            "Rose Powder",
            "Petal",
            "women",
            ["Rose", "Iris", "Musk"],
            {"rose": 1.0, "powdery": 0.9},
        ),
    ]
    return pd.DataFrame(rows)


class FakeEmbedder:
    """Bag of words hashed into 64 numbers. Shared words = similar vectors."""

    name = "fake"

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(64, dtype=np.float32)
        for word in text.lower().replace(",", " ").replace(".", " ").split():
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._one(text)


@pytest.fixture
def cards(perfumes: pd.DataFrame) -> pd.DataFrame:
    return build_cards(perfumes)


@pytest.fixture
def index(cards: pd.DataFrame) -> Index:
    embedder = FakeEmbedder()
    return Index(cards, embedder.embed_documents(cards["card_text"].tolist()), embedder)


class FakeLLM:
    """Returns a fixed plan and records what it was asked."""

    name = "fake"

    def __init__(self, plan: BaseModel, answer: str = "Try Beach Day.") -> None:
        self.plan = plan
        self.answer = answer
        self.calls: list[tuple[str, list[Message]]] = []

    def complete(self, system: str, messages: list[Message]) -> str:
        self.calls.append((system, messages))
        return self.answer

    def structured[T: BaseModel](self, system: str, messages: list[Message], schema: type[T]) -> T:
        self.calls.append((system, messages))
        return schema.model_validate(self.plan.model_dump())
