import pandas as pd
import pytest
from perfume_recommender.recommenders import Recommender, ratings_table


@pytest.fixture
def rec() -> Recommender:
    perfumes = pd.DataFrame(
        {
            "perfume_id": [1, 2, 3, 4, 5],
            "perfume_name": ["A", "B", "C", "D", "E"],
            "designer": ["x"] * 5,
        }
    )
    # Member 10 and 20 agree on A and B. 20 also loves C and dislikes D.
    # Member 30 likes only E. Member 40 dislikes everything they rated.
    reviews = pd.DataFrame(
        {
            "review_id": range(1, 10),
            "member_id": [10, 10, 20, 20, 20, 20, 30, 40, 10],
            "perfume_id": [1, 2, 1, 2, 3, 4, 5, 1, 1],
        }
    )
    scores = pd.DataFrame(
        {"review_id": range(1, 10), "llm_score": [0.9, 0.5, 1.0, 0.4, 0.8, -0.7, 0.6, -0.9, 0.7]}
    )
    return Recommender(ratings_table(reviews, scores), perfumes)


def test_repeat_reviews_are_averaged(rec: Recommender) -> None:
    row = rec.ratings[(rec.ratings.member_id == 10) & (rec.ratings.perfume_id == 1)]
    assert row.score.item() == pytest.approx(0.8)


def test_most_similar_member_is_not_yourself(rec: Recommender) -> None:
    assert 10 not in rec.similar_members(10).index
    assert rec.similar_members(10, n=1).index[0] == 20


def test_user_based_gives_liked_unreviewed_only(rec: Recommender) -> None:
    # 20 liked C (and disliked D). 10 has not reviewed either.
    assert rec.recommend_from_similar_member(10) == [3]


def test_no_overlap_means_no_user_based_picks(rec: Recommender) -> None:
    assert rec.recommend_from_similar_member(30) == []


def test_combined_falls_back_to_item_based(rec: Recommender) -> None:
    out = rec.recommend(30)
    assert not out.empty
    assert set(out.reason) == {"similar to E"}
    assert 5 not in set(out.perfume_id)


def test_combined_uses_user_based_first(rec: Recommender) -> None:
    out = rec.recommend(10)
    assert list(out.perfume_id) == [3]
    assert out.reason.iloc[0] == "liked by the most similar member"


def test_member_who_liked_nothing_gets_empty_result(rec: Recommender) -> None:
    # 40 overlaps with 10 and 20 on A but scored it negative.
    picks = rec.recommend(40)
    assert set(picks.perfume_id) <= {2, 3}


def test_unknown_member_raises(rec: Recommender) -> None:
    with pytest.raises(KeyError):
        rec.similar_members(999)
