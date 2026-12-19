"""
Score how much each reviewer liked the perfume they reviewed.

The 2019 notebook used VADER for this. VADER reads general social-media
mood, so it calls most perfume reviews positive, even ones that say
"headache" or "scrubber". Here an LLM (Claude Haiku 5.5) reads each review
and gives one score from -1 (hated it) to 1 (loved it). The score is a
drop-in replacement for the old `vader_sentiment` column.

Commands (run from the repo root, with ANTHROPIC_API_KEY set):

    # 1. Try it on a sample, side by side with VADER (normal API, a few minutes)
    uv run python -m perfume_recommender.sentiment test DATA_DIR --n 1000

    # 2. Score every review with the Batch API (half price, up to 24 hours)
    uv run python -m perfume_recommender.sentiment submit DATA_DIR
    uv run python -m perfume_recommender.sentiment status DATA_DIR
    uv run python -m perfume_recommender.sentiment collect DATA_DIR

DATA_DIR is the folder with perfumes.parquet and reviews.parquet. Scores are
saved there as llm_scores.parquet (review_id, llm_score).
"""

from __future__ import annotations

import argparse
import html
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import anthropic
import pandas as pd
from anthropic.types import Message
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

MODEL = "claude-haiku-5-5"
REVIEWS_PER_REQUEST = 20
# A batch may hold 256 MB. 5,000 requests of 20 reviews stay well under it.
REQUESTS_PER_BATCH = 5_000

SCORES_FILE = "llm_scores.parquet"
BATCH_STATE_FILE = "llm_batches.json"

SYSTEM_PROMPT = """\
You rate perfume reviews from Fragrantica.

For each review, give one score from -1 to 1 for how much the reviewer likes \
the perfume they are reviewing, for themselves.

-1 = hates it, would never wear it, scrubbed it off, gave it away.
-0.5 = dislikes it, disappointed.
0 = neutral, mixed, or no opinion (only describes the notes).
0.5 = likes it.
1 = loves it, a favourite, a signature, bought more bottles.

Rules:
- Judge the reviewer's verdict, not the mood of the words. "Dirty", "animalic", \
"smoky", "like a dead animal" can be praise. "Pretty", "sweet" can be complaints.
- If the review has updates, the latest opinion wins.
- If the review compares perfumes, score only the perfume under review.
- Complaints about price, bottle, or longevity lower the score only as much as \
the reviewer cares about them.
- Sarcasm counts as what the reviewer means.

Return one entry per review, using the review_id given."""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "scores": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "review_id": {"type": "integer"},
                    "score": {"type": "number"},
                },
                "required": ["review_id", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["scores"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------
# Building requests
# --------------------------------------------------------------------------


def chunks(reviews: pd.DataFrame, size: int = REVIEWS_PER_REQUEST) -> Iterator[pd.DataFrame]:
    """Split reviews into groups of `size`, in a fixed order (by review_id)."""
    ordered = reviews.sort_values("review_id")
    for start in range(0, len(ordered), size):
        yield ordered.iloc[start : start + size]


def user_message(chunk: pd.DataFrame) -> str:
    """The reviews of one request, each tagged with its id and perfume."""
    parts = []
    for row in chunk.itertuples(index=False):
        parts.append(
            f'<review review_id="{row.review_id}" perfume="{html.escape(str(row.perfume_name))}" '
            f'designer="{html.escape(str(row.designer))}">\n{row.review}\n</review>'
        )
    return "\n\n".join(parts)


def request_params(chunk: pd.DataFrame) -> MessageCreateParamsNonStreaming:
    """Messages API parameters to score one chunk of reviews."""
    return MessageCreateParamsNonStreaming(
        model=MODEL,
        # About 15 tokens per score. Leaves plenty of room for 20 reviews.
        max_tokens=2048,
        # A simple rating task: no thinking needed, which keeps output tokens low.
        thinking={"type": "disabled"},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message(chunk)}],
        output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    )


# --------------------------------------------------------------------------
# Reading answers
# --------------------------------------------------------------------------


def parse_scores(message: Message, expected_ids: Iterable[int]) -> dict[int, float]:
    """Pull {review_id: score} out of one answer.

    Drops ids that were not asked for, and clips scores to [-1, 1].
    Returns an empty dict if the answer was cut off or refused.
    """
    if message.stop_reason != "end_turn":
        return {}
    text = next((b.text for b in message.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    wanted = set(expected_ids)
    scores: dict[int, float] = {}
    for item in data.get("scores", []):
        review_id = int(item["review_id"])
        if review_id in wanted:
            scores[review_id] = max(-1.0, min(1.0, float(item["score"])))
    return scores


def to_frame(scores: dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({"review_id": list(scores), "llm_score": list(scores.values())})


# --------------------------------------------------------------------------
# Small sample, normal API: fast feedback before paying for the full run
# --------------------------------------------------------------------------


def score_now(reviews: pd.DataFrame, client: anthropic.Anthropic | None = None) -> pd.DataFrame:
    """Score reviews one request at a time. For samples, not for all 331k."""
    client = client or anthropic.Anthropic()
    scores: dict[int, float] = {}
    for i, chunk in enumerate(chunks(reviews), start=1):
        message = client.messages.create(**request_params(chunk))
        scores.update(parse_scores(message, chunk["review_id"]))
        print(f"  request {i}: {len(scores)} reviews scored so far")
    return to_frame(scores)


def vader_scores(reviews: pd.DataFrame) -> pd.Series:
    """The old VADER compound score, for comparison."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore[import-untyped]

    analyser = SentimentIntensityAnalyzer()
    return reviews["review"].map(lambda text: analyser.polarity_scores(text)["compound"])


def compare_with_vader(reviews: pd.DataFrame, llm: pd.DataFrame) -> pd.DataFrame:
    """One row per review with both scores, plus a short summary printout."""
    both = reviews.merge(llm, on="review_id")
    both["vader_score"] = vader_scores(both)
    print(f"\nScored {len(both)} of {len(reviews)} reviews.")
    print(
        f"Share scored positive:  VADER {(both.vader_score > 0).mean():.0%}, "
        f"LLM {(both.llm_score > 0).mean():.0%}"
    )
    print(
        f"Share scored negative:  VADER {(both.vader_score < 0).mean():.0%}, "
        f"LLM {(both.llm_score < 0).mean():.0%}"
    )
    print(f"Correlation between the two: {both.vader_score.corr(both.llm_score):.2f}")
    biggest = (both.vader_score - both.llm_score).abs().sort_values(ascending=False).index[:5]
    print("\nWhere they disagree most:")
    for row in both.loc[biggest].itertuples():
        print(f"\n  VADER {row.vader_score:+.2f} | LLM {row.llm_score:+.2f} | {row.perfume_name}")
        print(f"  {str(row.review)[:300]}")
    return both


# --------------------------------------------------------------------------
# Full run, Batch API: half price
# --------------------------------------------------------------------------


def submit(
    reviews: pd.DataFrame, data_dir: Path, client: anthropic.Anthropic | None = None
) -> list[str]:
    """Send all reviews to the Batch API. Saves the batch ids to data_dir."""
    client = client or anthropic.Anthropic()
    requests = [
        Request(custom_id=f"chunk-{i}", params=request_params(chunk))
        for i, chunk in enumerate(chunks(reviews))
    ]
    batch_ids = []
    for start in range(0, len(requests), REQUESTS_PER_BATCH):
        batch = client.messages.batches.create(
            requests=requests[start : start + REQUESTS_PER_BATCH]
        )
        batch_ids.append(batch.id)
        print(
            f"  submitted {batch.id} ({min(start + REQUESTS_PER_BATCH, len(requests))} of {len(requests)} requests)"
        )
    state = {"batch_ids": batch_ids, "reviews_per_request": REVIEWS_PER_REQUEST}
    (data_dir / BATCH_STATE_FILE).write_text(json.dumps(state, indent=2))
    return batch_ids


def load_batch_ids(data_dir: Path) -> list[str]:
    state = json.loads((data_dir / BATCH_STATE_FILE).read_text())
    return list(state["batch_ids"])


def status(data_dir: Path, client: anthropic.Anthropic | None = None) -> bool:
    """Print progress. True when every batch has ended."""
    client = client or anthropic.Anthropic()
    all_done = True
    for batch_id in load_batch_ids(data_dir):
        batch = client.messages.batches.retrieve(batch_id)
        counts = batch.request_counts
        print(
            f"  {batch_id}: {batch.processing_status} | done {counts.succeeded}, "
            f"errors {counts.errored}, waiting {counts.processing}"
        )
        all_done = all_done and batch.processing_status == "ended"
    return all_done


def collect(
    reviews: pd.DataFrame, data_dir: Path, client: anthropic.Anthropic | None = None
) -> pd.DataFrame:
    """Download results and save llm_scores.parquet. Lists any reviews missed."""
    client = client or anthropic.Anthropic()
    ids_by_chunk = {
        f"chunk-{i}": list(chunk["review_id"]) for i, chunk in enumerate(chunks(reviews))
    }
    scores: dict[int, float] = {}
    for batch_id in load_batch_ids(data_dir):
        for result in client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                scores.update(parse_scores(result.result.message, ids_by_chunk[result.custom_id]))
    scored = to_frame(scores)
    scored.to_parquet(data_dir / SCORES_FILE, index=False)
    missing = len(reviews) - len(scored)
    print(f"Saved {len(scored)} scores to {data_dir / SCORES_FILE}. Missing: {missing}.")
    return scored


def load_scores(data_dir: str | Path) -> pd.DataFrame:
    """The saved LLM scores: review_id, llm_score."""
    return pd.read_parquet(Path(data_dir) / SCORES_FILE)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["test", "submit", "status", "collect"])
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--n", type=int, default=1000, help="sample size for 'test'")
    args = parser.parse_args(argv)

    reviews = pd.read_parquet(args.data_dir / "reviews.parquet")

    if args.command == "test":
        sample = reviews.sample(args.n, random_state=0)
        print(f"Scoring {len(sample)} reviews with {MODEL}...")
        both = compare_with_vader(sample, score_now(sample))
        out = args.data_dir / "llm_vs_vader_sample.csv"
        both.to_csv(out, index=False)
        print(f"\nFull comparison saved to {out}")
    elif args.command == "submit":
        submit(reviews, args.data_dir)
    elif args.command == "status":
        status(args.data_dir)
    elif args.command == "collect":
        collect(reviews, args.data_dir)


if __name__ == "__main__":
    main()
