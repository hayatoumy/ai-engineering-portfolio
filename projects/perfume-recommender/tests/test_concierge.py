import pandas as pd
from conftest import FakeLLM
from perfume_recommender.cards import build_cards, card_text
from perfume_recommender.concierge import SCOPE_REPLY, Concierge
from perfume_recommender.planner import Plan
from perfume_recommender.search import Filters, Index


def test_card_text_has_the_facts(perfumes: pd.DataFrame) -> None:
    card = build_cards(perfumes).iloc[1]
    text = card_text(card, summary="People call it a warm hug.")
    assert "Vanilla Night by Sweet House" in text
    assert "Launched: 1995" in text
    assert "longevity long lasting" in text
    assert "What reviewers say: People call it a warm hug." in text


def test_card_text_says_when_year_is_unknown(perfumes: pd.DataFrame) -> None:
    assert "Launched: unknown" in build_cards(perfumes).iloc[0]["card_text"]


def test_out_of_scope_skips_search_and_answer(index: Index) -> None:
    llm = FakeLLM(Plan(intent="out_of_scope"))
    turn = Concierge(llm, index).ask("How much is it?")
    assert turn.answer == SCOPE_REPLY
    assert turn.picks.empty
    assert len(llm.calls) == 1  # the plan only


def test_search_turn_sends_only_retrieved_cards(index: Index) -> None:
    plan = Plan(intent="search", query="lemon beach", filters=Filters(exclude_notes=["oud"]))
    llm = FakeLLM(plan)
    turn = Concierge(llm, index).ask("beach scent, no oud")
    assert 3 not in set(turn.picks["perfume_id"])
    sent = llm.calls[-1][1][-1].content
    assert "Beach Day" in sent
    assert "Oud Royale" not in sent


def test_year_rule_adds_a_note(index: Index) -> None:
    llm = FakeLLM(Plan(intent="search", filters=Filters(year_max=2000)))
    turn = Concierge(llm, index).ask("old school")
    assert any("unknown" in note for note in turn.notes)


def test_similar_to_unknown_perfume_falls_back_to_search(index: Index) -> None:
    llm = FakeLLM(Plan(intent="similar_to", perfumes=["Nonexistent Thing"], query="woody"))
    turn = Concierge(llm, index).ask("like Nonexistent Thing")
    assert any("Couldn't find" in note for note in turn.notes)
    assert not turn.picks.empty


def test_about_perfume_includes_reviews(index: Index) -> None:
    reviews = pd.DataFrame(
        {
            "review_id": [1, 2],
            "perfume_id": [2, 2],
            "review": ["Smells like cake.", "Gave me a headache."],
            "llm_score": [0.9, -0.8],
        }
    )
    llm = FakeLLM(Plan(intent="about_perfume", perfumes=["Vanilla Night"]))
    turn = Concierge(llm, index, reviews=reviews).ask("what do people hate about Vanilla Night?")
    assert list(turn.picks["perfume_id"]) == [2]
    sent = llm.calls[-1][1][-1].content
    assert "headache" in sent


def test_history_is_kept_and_trimmed(index: Index) -> None:
    concierge = Concierge(FakeLLM(Plan(intent="search", query="x")), index)
    for i in range(5):
        concierge.ask(f"request {i}")
    assert len(concierge.history) == 6
    assert concierge.history[-2].content == "request 4"
