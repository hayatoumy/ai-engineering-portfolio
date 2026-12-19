import json

import pandas as pd
from anthropic.types import Message, TextBlock
from perfume_recommender.sentiment import (
    OUTPUT_SCHEMA,
    chunks,
    parse_scores,
    request_params,
    user_message,
)


def fake_message(payload: object, stop_reason: str = "end_turn") -> Message:
    return Message.model_construct(
        content=[TextBlock.model_construct(type="text", text=json.dumps(payload))],
        stop_reason=stop_reason,
    )


def reviews(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": range(n, 0, -1),
            "perfume_name": ['Say "Hi"'] * n,
            "designer": ["D&G"] * n,
            "review": ["lovely"] * n,
        }
    )


def test_chunks_are_ordered_and_sized() -> None:
    parts = list(chunks(reviews(45), size=20))
    assert [len(p) for p in parts] == [20, 20, 5]
    assert list(parts[0].review_id) == list(range(1, 21))


def test_user_message_escapes_names() -> None:
    text = user_message(reviews(1))
    assert 'perfume="Say &quot;Hi&quot;"' in text
    assert 'designer="D&amp;G"' in text


def test_request_uses_structured_output() -> None:
    output_config = request_params(reviews(2))["output_config"]
    assert output_config["format"] == {"type": "json_schema", "schema": OUTPUT_SCHEMA}


def test_parse_scores_keeps_asked_ids_and_clips() -> None:
    msg = fake_message(
        {
            "scores": [
                {"review_id": 1, "score": 0.5},
                {"review_id": 2, "score": 3},
                {"review_id": 99, "score": 0.1},
            ]
        }
    )
    assert parse_scores(msg, [1, 2]) == {1: 0.5, 2: 1.0}


def test_parse_scores_ignores_cut_off_answers() -> None:
    msg = fake_message({"scores": [{"review_id": 1, "score": 0.5}]}, stop_reason="max_tokens")
    assert parse_scores(msg, [1]) == {}
