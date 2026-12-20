"""
One "card" per perfume: everything the concierge knows about it, as text.

A card holds the facts (notes, accords, season votes, longevity...) plus a
short "what people say" summary written from its reviews. Cards are what the
search embeds and what the chat model reads.

Commands (run from the repo root):

    # 1. Review summaries: try 5 perfumes first (normal API, a few cents)
    uv run python -m perfume_recommender.cards summaries-test DATA_DIR

    # 2. All perfumes with the Batch API (half price, ~$1.50, up to 24 hours)
    uv run python -m perfume_recommender.cards summaries-submit DATA_DIR
    uv run python -m perfume_recommender.cards summaries-status DATA_DIR
    uv run python -m perfume_recommender.cards summaries-collect DATA_DIR

    # 3. Build cards and embeddings (free, local, a few minutes)
    uv run python -m perfume_recommender.cards build DATA_DIR

The summaries always use Claude Haiku 5.5 (a one-time job, ~25M tokens). The
chat model is separate and swappable (see llm.py). Step 3 works without
summaries too; cards then have facts and descriptions only.

Files written to DATA_DIR: review_summaries.parquet and card_embeddings.npz.
Cards themselves are rebuilt from the parquet files at startup (about a
second), so rerun `build` whenever the summaries change.
"""

from __future__ import annotations

import argparse
import html
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

SUMMARY_MODEL = "claude-haiku-5-5"
MAX_REVIEWS_PER_PERFUME = 150
MAX_WORDS_PER_REVIEW = 300  # a few reviews are essays; keep each request small
# A batch may hold 256 MB. 1,000 requests of up to 150 reviews stay under it.
REQUESTS_PER_BATCH = 1_000
MIN_PERFORMANCE_VOTES = 10

SUMMARIES_FILE = "review_summaries.parquet"
SUMMARY_BATCH_STATE_FILE = "summary_batches.json"

SEASONS = ["winter", "spring", "summer", "fall"]
LONGEVITY = {  # column: level, 1 (poor) to 5 (very long lasting)
    "longevity_poor": 1,
    "longevity_weak": 2,
    "longevity_moderate": 3,
    "longevity_long_lasting": 4,
    "longevity_very_long_lasting": 5,
}
SILLAGE = {  # column: level, 1 (soft) to 4 (enormous)
    "sillage_soft": 1,
    "sillage_moderate": 2,
    "sillage_heavy": 3,
    "sillage_enormous": 4,
}
LONGEVITY_WORDS = {1: "poor", 2: "weak", 3: "moderate", 4: "long lasting", 5: "very long lasting"}
SILLAGE_WORDS = {1: "soft", 2: "moderate", 3: "heavy", 4: "enormous"}

SUMMARY_PROMPT = """\
You summarise Fragrantica reviews of one perfume.

Write at most 120 words of plain prose, no headings or lists, covering:
- the vibe and what it smells like to people (comparisons, places, moods)
- what people love about it
- common complaints
- what reviewers say about longevity, projection, season and occasion

Report the reviewers' views, not your own. Say "some" or "many" to show how \
common a view is. If reviews disagree, say so. Do not invent facts that are \
not in the reviews.

With fewer than 5 reviews, say how many there are, never write "many", and \
keep it short. Leave out price, shops and availability. Write only the \
summary: no notes about this task or who it is for."""


# --------------------------------------------------------------------------
# Facts: derived columns used for filters and card text
# --------------------------------------------------------------------------


def _as_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    return [str(v) for v in value]


def _accords(value: Any) -> dict[str, float]:
    if not isinstance(value, str) or not value:
        return {}
    return {str(k): float(v) for k, v in json.loads(value).items()}


def _weighted_level(row: pd.Series, levels: dict[str, int]) -> tuple[float, int]:
    """Average vote level and number of votes. NaN if no votes."""
    votes = np.array([float(row.get(col) or 0) for col in levels])
    total = int(votes.sum())
    if total == 0:
        return float("nan"), 0
    return float((votes * np.array(list(levels.values()))).sum() / total), total


def add_facts(perfumes: pd.DataFrame) -> pd.DataFrame:
    """Add filter-ready columns to the perfumes table.

    season_<s>, day, night: share of the top vote (1.0 = the most voted).
    longevity, sillage: average vote level, NaN under MIN_PERFORMANCE_VOTES.
    notes_lower, accords_lower: lowercase text for exact include/exclude checks.
    """
    out = perfumes.copy()
    seasons = out[SEASONS].astype(float).fillna(0)
    top = seasons.max(axis=1).replace(0, np.nan)
    for season in SEASONS:
        out[f"season_{season}"] = (seasons[season] / top).fillna(0)
    day_night = out[["day", "night"]].astype(float).fillna(0)
    top_dn = day_night.max(axis=1).replace(0, np.nan)
    out["day_share"] = (day_night["day"] / top_dn).fillna(0)
    out["night_share"] = (day_night["night"] / top_dn).fillna(0)

    for name, levels in (("longevity", LONGEVITY), ("sillage", SILLAGE)):
        pairs = out.apply(lambda r, lv=levels: _weighted_level(r, lv), axis=1)
        out[name] = [level if votes >= MIN_PERFORMANCE_VOTES else np.nan for level, votes in pairs]
        out[f"{name}_votes"] = [votes for _, votes in pairs]

    out["accords_dict"] = out["main_accords"].map(_accords)
    out["notes_lower"] = out["all_notes"].map(lambda n: " | ".join(_as_list(n)).lower())
    out["accords_lower"] = out["accords_dict"].map(lambda a: " | ".join(a).lower())
    out["noses_list"] = out["noses"].map(_as_list)
    return out


# --------------------------------------------------------------------------
# Card text
# --------------------------------------------------------------------------


def _top(shares: dict[str, float], cutoff: float = 0.6) -> list[str]:
    return [k for k, v in sorted(shares.items(), key=lambda kv: -kv[1]) if v >= cutoff]


def card_text(row: pd.Series, summary: str | None = None) -> str:
    """The card as plain text. This is what gets embedded and shown to the model."""
    lines = [f"{row['perfume_name']} by {row['designer']} (id {row['perfume_id']})"]
    year = row["launch_year"]
    lines.append(
        f"For: {row['gender']}. Launched: {int(year) if pd.notna(year) else 'unknown'}."
        + (f" Family: {row['group']}." if isinstance(row.get("group"), str) else "")
    )
    if row["noses_list"]:
        lines.append(f"Nose: {', '.join(row['noses_list'])}.")
    if row["accords_dict"]:
        lines.append(f"Main accords: {', '.join(list(row['accords_dict'])[:8])}.")
    pyramid = [
        (label, _as_list(row.get(col)))
        for label, col in (("Top", "top_notes"), ("Heart", "middle_notes"), ("Base", "base_notes"))
    ]
    if any(notes for _, notes in pyramid) and row.get("has_pyramid"):
        for label, notes in pyramid:
            if notes:
                lines.append(f"{label} notes: {', '.join(notes)}.")
    elif _as_list(row.get("all_notes")):
        lines.append(f"Notes: {', '.join(_as_list(row.get('all_notes')))}.")

    seasons = _top({s: row[f"season_{s}"] for s in SEASONS})
    when = _top({"day": row["day_share"], "night": row["night_share"]})
    if seasons or when:
        lines.append(f"Best for (votes): {', '.join(seasons + when)}.")
    perf = []
    if pd.notna(row["longevity"]):
        perf.append(f"longevity {LONGEVITY_WORDS[round(row['longevity'])]}")
    if pd.notna(row["sillage"]):
        perf.append(f"sillage {SILLAGE_WORDS[round(row['sillage'])]}")
    if perf:
        lines.append(f"Performance (votes): {', '.join(perf)}.")
    if pd.notna(row.get("rating")):
        lines.append(f"Rating: {row['rating']:.2f}/5 from {int(row['rating_count'] or 0)} votes.")
    if isinstance(row.get("description"), str):
        lines.append(f"Description: {row['description'].strip()}")
    if summary:
        lines.append(f"What reviewers say: {summary.strip()}")
    return "\n".join(lines)


def build_cards(perfumes: pd.DataFrame, summaries: pd.DataFrame | None = None) -> pd.DataFrame:
    """Perfumes with facts and a card_text column, one row per perfume."""
    cards = add_facts(perfumes)
    by_id: dict[int, str] = {}
    if summaries is not None:
        by_id = dict(zip(summaries["perfume_id"], summaries["summary"], strict=True))
    cards["card_text"] = [
        card_text(row, by_id.get(int(row["perfume_id"]))) for _, row in cards.iterrows()
    ]
    return cards.reset_index(drop=True)


# --------------------------------------------------------------------------
# Review summaries (Claude Haiku 5.5)
# --------------------------------------------------------------------------


def sample_reviews(reviews: pd.DataFrame, cap: int = MAX_REVIEWS_PER_PERFUME) -> pd.DataFrame:
    """Up to `cap` reviews per perfume, a fixed random sample."""
    shuffled = reviews.sample(frac=1, random_state=0)
    return shuffled.groupby("perfume_id").head(cap).sort_values(["perfume_id", "review_id"])


def by_perfume(reviews: pd.DataFrame) -> Iterator[tuple[int, pd.DataFrame]]:
    for perfume_id, group in sample_reviews(reviews).groupby("perfume_id"):
        yield int(cast(int, perfume_id)), group


def summary_message(group: pd.DataFrame) -> str:
    first = group.iloc[0]
    parts = [f"Perfume: {first['perfume_name']} by {first['designer']} ({len(group)} reviews)\n"]
    for text in group["review"]:
        words = str(text).split()
        clipped = " ".join(words[:MAX_WORDS_PER_REVIEW]) + (
            " ..." if len(words) > MAX_WORDS_PER_REVIEW else ""
        )
        parts.append(f"<review>\n{html.escape(clipped, quote=False)}\n</review>")
    return "\n".join(parts)


def summary_params(group: pd.DataFrame) -> Any:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming

    return MessageCreateParamsNonStreaming(
        model=SUMMARY_MODEL,
        max_tokens=600,
        # A plain summary: no thinking needed, keeps output tokens low.
        thinking={"type": "disabled"},
        system=SUMMARY_PROMPT,
        messages=[{"role": "user", "content": summary_message(group)}],
    )


def summary_text(message: Any) -> str | None:
    if message.stop_reason != "end_turn":
        return None
    text = "".join(b.text for b in message.content if b.type == "text").strip()
    return text or None


def summaries_test(reviews: pd.DataFrame, n: int = 5) -> None:
    """Summarise n random perfumes with the normal API and print them."""
    import anthropic

    client = anthropic.Anthropic()
    ids = reviews["perfume_id"].drop_duplicates().sample(n, random_state=1)
    for perfume_id, group in by_perfume(reviews[reviews["perfume_id"].isin(ids)]):
        message = client.messages.create(**summary_params(group))
        print(f"\n--- {group.iloc[0]['perfume_name']} ({perfume_id}, {len(group)} reviews)")
        print(summary_text(message))


def summaries_submit(reviews: pd.DataFrame, data_dir: Path) -> list[str]:
    import anthropic
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    requests = [
        Request(custom_id=f"perfume-{pid}", params=summary_params(group))
        for pid, group in by_perfume(reviews)
    ]
    batch_ids = []
    for start in range(0, len(requests), REQUESTS_PER_BATCH):
        batch = client.messages.batches.create(
            requests=requests[start : start + REQUESTS_PER_BATCH]
        )
        batch_ids.append(batch.id)
        done = min(start + REQUESTS_PER_BATCH, len(requests))
        print(f"  submitted {batch.id} ({done} of {len(requests)} perfumes)")
    (data_dir / SUMMARY_BATCH_STATE_FILE).write_text(json.dumps({"batch_ids": batch_ids}, indent=2))
    return batch_ids


def _batch_ids(data_dir: Path) -> list[str]:
    return list(json.loads((data_dir / SUMMARY_BATCH_STATE_FILE).read_text())["batch_ids"])


def summaries_status(data_dir: Path) -> bool:
    import anthropic

    client = anthropic.Anthropic()
    all_done = True
    for batch_id in _batch_ids(data_dir):
        batch = client.messages.batches.retrieve(batch_id)
        c = batch.request_counts
        print(
            f"  {batch_id}: {batch.processing_status} | done {c.succeeded}, "
            f"errors {c.errored}, waiting {c.processing}"
        )
        all_done = all_done and batch.processing_status == "ended"
    return all_done


def summaries_collect(data_dir: Path) -> pd.DataFrame:
    import anthropic

    client = anthropic.Anthropic()
    rows = []
    for batch_id in _batch_ids(data_dir):
        for result in client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                text = summary_text(result.result.message)
                if text:
                    rows.append(
                        {"perfume_id": int(result.custom_id.split("-")[1]), "summary": text}
                    )
    out = pd.DataFrame(rows, columns=["perfume_id", "summary"])
    out.to_parquet(data_dir / SUMMARIES_FILE, index=False)
    print(f"Saved {len(out)} summaries to {data_dir / SUMMARIES_FILE}.")
    return out


# --------------------------------------------------------------------------
# Build cards + embeddings
# --------------------------------------------------------------------------


def load_cards(data_dir: Path) -> pd.DataFrame:
    """Cards from perfumes.parquet, plus review summaries when they exist."""
    perfumes = pd.read_parquet(data_dir / "perfumes.parquet")
    summaries_path = data_dir / SUMMARIES_FILE
    summaries = pd.read_parquet(summaries_path) if summaries_path.exists() else None
    return build_cards(perfumes, summaries)


def build(data_dir: Path) -> None:
    from perfume_recommender.search import EMBEDDINGS_FILE, FastEmbedder, save_embeddings

    if not (data_dir / SUMMARIES_FILE).exists():
        print("No review_summaries.parquet yet. Building cards from facts only.")
    cards = load_cards(data_dir)
    embedder = FastEmbedder()
    print(f"Embedding {len(cards)} cards with {embedder.name} (first run downloads the model)...")
    vectors = embedder.embed_documents(cards["card_text"].tolist())
    save_embeddings(data_dir, cards["perfume_id"].to_numpy(), vectors, embedder.name)
    print(f"Saved embeddings to {data_dir / EMBEDDINGS_FILE}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=[
            "summaries-test",
            "summaries-submit",
            "summaries-status",
            "summaries-collect",
            "build",
        ],
    )
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args(argv)

    if args.command == "build":
        build(args.data_dir)
        return
    if args.command == "summaries-status":
        summaries_status(args.data_dir)
        return
    if args.command == "summaries-collect":
        summaries_collect(args.data_dir)
        return
    reviews = pd.read_parquet(args.data_dir / "reviews.parquet")
    if args.command == "summaries-test":
        summaries_test(reviews)
    else:
        summaries_submit(reviews, args.data_dir)


if __name__ == "__main__":
    main()
