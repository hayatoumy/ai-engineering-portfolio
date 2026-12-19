"""
Usage examples, like the end of the 2019 notebook.

    uv run python -m perfume_recommender.examples DATA_DIR
    uv run python -m perfume_recommender.examples DATA_DIR --scores vader

--scores llm   (default) uses llm_scores.parquet, made by sentiment.py.
--scores vader uses the old VADER scores (computed once, then saved), so the
               two can be compared on the same members.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from perfume_recommender.recommenders import Recommender, ratings_table
from perfume_recommender.sentiment import load_scores, vader_scores

# The two members used in the notebook. Both are in the full data too.
NOTEBOOK_MEMBERS = [1020788, 28013]
N_RANDOM = 3


def get_scores(data_dir: Path, which: str, reviews: pd.DataFrame) -> pd.DataFrame:
    if which == "llm":
        return load_scores(data_dir)
    path = data_dir / "vader_scores.parquet"
    if not path.exists():
        print("Computing VADER scores for every review (a few minutes, once)...")
        out = pd.DataFrame(
            {"review_id": reviews["review_id"], "vader_score": vader_scores(reviews)}
        )
        out.to_parquet(path, index=False)
    return pd.read_parquet(path)


def show(rec: Recommender, member_id: int) -> None:
    mine = rec.rated_by(member_id)
    print(f"\n=== Member {member_id} ({len(mine)} perfumes rated) ===")
    favourites = rec.describe(list(mine["perfume_id"].head(3)))
    print("Their top 3:", ", ".join(favourites["perfume_name"].astype(str)))
    picks = rec.recommend(member_id)
    if picks.empty:
        print("No recommendations (this member liked nothing).")
    else:
        print(picks[["perfume_name", "designer", "reason"]].to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--scores", choices=["llm", "vader"], default="llm")
    parser.add_argument("--seed", type=int, default=42, help="picks the random members")
    args = parser.parse_args(argv)

    perfumes = pd.read_parquet(args.data_dir / "perfumes.parquet")
    reviews = pd.read_parquet(args.data_dir / "reviews.parquet")
    scores = get_scores(args.data_dir, args.scores, reviews)
    score_col = "llm_score" if args.scores == "llm" else "vader_score"

    rec = Recommender(ratings_table(reviews, scores, score_col), perfumes)
    print(
        f"Using {args.scores.upper()} scores. "
        f"{len(rec.member_ids):,} members, {len(rec.perfume_ids):,} perfumes."
    )

    random_members = (
        rec.ratings["member_id"].drop_duplicates().sample(N_RANDOM, random_state=args.seed)
    )
    for member_id in [*NOTEBOOK_MEMBERS, *random_members]:
        show(rec, int(member_id))


if __name__ == "__main__":
    main()
