from typing import Any

import numpy as np
import pandas as pd
import pytest
from perfume_recommender.search import Filters, Index, broken_rules, filter_mask


def ids(frame: pd.DataFrame) -> set[int]:
    return {int(p) for p in frame["perfume_id"]}


def kept(cards: pd.DataFrame, **rules: Any) -> set[int]:
    return ids(cards[filter_mask(cards, Filters.model_validate(rules))])


def test_no_rules_keeps_everything(cards: pd.DataFrame) -> None:
    assert kept(cards) == {1, 2, 3, 4, 5}


def test_exclude_matches_notes_and_accords(cards: pd.DataFrame) -> None:
    # "Agarwood (Oud)" is a note, "powdery" is an accord.
    assert kept(cards, exclude_notes=["oud"]) == {1, 2, 4, 5}
    assert kept(cards, exclude_notes=["powdery"]) == {1, 3, 4}


def test_include_needs_every_note(cards: pd.DataFrame) -> None:
    assert kept(cards, include_notes=["rose"]) == {3, 5}
    assert kept(cards, include_notes=["rose", "saffron"]) == {3}


def test_season_and_time_of_day(cards: pd.DataFrame) -> None:
    assert 1 in kept(cards, seasons=["summer"])
    assert 2 not in kept(cards, seasons=["summer"])
    assert kept(cards, time_of_day="night") >= {2}
    assert 1 not in kept(cards, time_of_day="night")


def test_year_rule_drops_unknown_years(cards: pd.DataFrame) -> None:
    assert kept(cards, year_max=2000) == {2}
    assert kept(cards, year_min=2010) == {3}


def test_gender_designer_nose(cards: pd.DataFrame) -> None:
    assert kept(cards, genders=["men"]) == {3}
    assert kept(cards, designers=["sweet house"]) == {2}
    assert kept(cards, noses=["kurkdjian"]) == {3}


def test_performance_needs_enough_votes(cards: pd.DataFrame) -> None:
    assert kept(cards, min_longevity="long lasting") == {2}
    assert kept(cards, min_sillage="heavy") == {3}


def test_broken_rules_names_the_rule(cards: pd.DataFrame) -> None:
    oud = cards[cards.perfume_id == 3].iloc[0]
    assert broken_rules(oud, Filters(exclude_notes=["oud"], genders=["men"])) == ["exclude_notes"]


def test_search_respects_filters_and_ranks_by_meaning(index: Index) -> None:
    out = index.search("lemon sea salt beach", Filters())
    assert int(out.iloc[0]["perfume_id"]) == 1
    out = index.search("lemon sea salt beach", Filters(genders=["women"]))
    assert ids(out) <= {2, 5}


def test_search_returns_empty_when_nothing_matches(index: Index) -> None:
    assert index.search("anything", Filters(genders=["men"], exclude_notes=["oud"])).empty


def test_similar_to_skips_the_anchor(index: Index) -> None:
    out = index.similar_to([5], Filters())
    assert 5 not in ids(out)
    assert len(out) == 4


def test_similar_to_uses_ratings_when_given(index: Index) -> None:
    ratings = pd.Series({4: 1.0})
    out = index.similar_to([1], Filters(), ratings_similarity=ratings)
    assert int(out.iloc[0]["perfume_id"]) == 4


def test_find_perfume(index: Index) -> None:
    assert index.find_perfume("vanilla night") == 2
    assert index.find_perfume("Oud Royal desert co") == 3
    assert index.find_perfume("zzzz") is None


def test_index_rejects_mismatched_vectors(cards: pd.DataFrame, index: Index) -> None:
    with pytest.raises(ValueError):
        Index(cards, np.zeros((2, 4)), index.embedder)
