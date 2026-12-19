"""
The two recommenders from the 2019 notebook, and the function that combines them.

Same ideas as before:

    User-based:  find the member whose ratings look most like yours (cosine
                 similarity), and suggest perfumes they liked that you haven't
                 reviewed.
    Item-based:  find perfumes whose ratings look most like a given perfume's.
    Combined:    try user-based first. If it finds nothing, take your 3
                 favourite perfumes and suggest the 3 most similar to each.

The "rating" is a sentiment score from -1 to 1 for each review. It used to come
from VADER. Now it comes from an LLM (see sentiment.py). Any score column works,
so the two can be compared.

Changes from the notebook, needed at full size (44k members, 4,951 perfumes):
    - The similarity tables are never built in full. A 44k x 44k member table
      would need about 15 GB. Only the row for the member asked about is computed.
    - The rating matrix is built once, not on every call.
    - Perfumes are matched by perfume_id. Some names belong to two perfumes.
    - Fallback uses only perfumes the member liked (score > 0), and never
      suggests perfumes the member already reviewed.
    - A "most similar" member with zero overlap is ignored, since that match is
      meaningless.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def ratings_table(
    reviews: pd.DataFrame, scores: pd.DataFrame, score_col: str = "llm_score"
) -> pd.DataFrame:
    """One rating per (member, perfume).

    `scores` has review_id and a score column. When a member reviewed the same
    perfume more than once, their scores are averaged (as pivot_table did).
    """
    merged = reviews[["review_id", "member_id", "perfume_id"]].merge(
        scores[["review_id", score_col]], on="review_id"
    )
    table = merged.groupby(["member_id", "perfume_id"], as_index=False)[score_col].mean()
    return pd.DataFrame(table).rename(columns={score_col: "score"})


def _normalize_rows(matrix: sparse.csr_matrix) -> sparse.csr_matrix:
    """Scale each row to length 1, so a dot product is a cosine similarity."""
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0  # empty rows stay all-zero
    return sparse.csr_matrix(sparse.diags(1.0 / norms) @ matrix)


class Recommender:
    """Holds the rating matrix and answers recommendation questions."""

    def __init__(self, ratings: pd.DataFrame, perfumes: pd.DataFrame) -> None:
        """
        ratings:  member_id, perfume_id, score (see ratings_table).
        perfumes: the perfumes table, for names in the output.
        """
        self.ratings = ratings
        self.perfumes = perfumes.set_index("perfume_id")[["perfume_name", "designer"]]

        self.member_ids = np.sort(ratings["member_id"].unique())
        self.perfume_ids = np.sort(ratings["perfume_id"].unique())
        rows = np.searchsorted(self.member_ids, ratings["member_id"])
        cols = np.searchsorted(self.perfume_ids, ratings["perfume_id"])
        matrix = sparse.csr_matrix(
            (ratings["score"].to_numpy(dtype=float), (rows, cols)),
            shape=(len(self.member_ids), len(self.perfume_ids)),
        )
        # Missing ratings count as 0, exactly like fillna(0) in the notebook.
        self._by_member = _normalize_rows(matrix)  # members x perfumes
        self._by_perfume = _normalize_rows(sparse.csr_matrix(matrix.T))  # perfumes x members

    # ---------------------------------------------------------------- helpers

    def _member_row(self, member_id: int) -> int:
        i = int(np.searchsorted(self.member_ids, member_id))
        if i >= len(self.member_ids) or self.member_ids[i] != member_id:
            raise KeyError(f"member {member_id} has no rated reviews")
        return i

    def _perfume_row(self, perfume_id: int) -> int:
        i = int(np.searchsorted(self.perfume_ids, perfume_id))
        if i >= len(self.perfume_ids) or self.perfume_ids[i] != perfume_id:
            raise KeyError(f"perfume {perfume_id} has no rated reviews")
        return i

    def rated_by(self, member_id: int) -> pd.DataFrame:
        """A member's ratings, best first."""
        mine = self.ratings[self.ratings["member_id"] == member_id]
        return mine.sort_values("score", ascending=False)

    def describe(self, perfume_ids: list[int]) -> pd.DataFrame:
        """Names and designers for a list of perfume ids."""
        return self.perfumes.reindex(perfume_ids).reset_index()

    # ------------------------------------------------------------- user-based

    def similar_members(self, member_id: int, n: int = 5) -> pd.Series:
        """The n members whose ratings are most like this member's."""
        i = self._member_row(member_id)
        sims = (self._by_member @ self._by_member[i].T).toarray().ravel()
        order = np.argsort(-sims)
        top = order[order != i][:n]  # not yourself
        return pd.Series(sims[top], index=self.member_ids[top], name="similarity")

    def recommend_from_similar_member(self, member_id: int, n: int = 10) -> list[int]:
        """Up to n perfumes the most similar member liked that this member hasn't reviewed.

        Ordered by how much the similar member liked them. (The notebook returned
        all of them, which can be 90+ perfumes for heavy reviewers.)
        """
        best = self.similar_members(member_id, n=1)
        if best.empty or best.iloc[0] <= 0:
            return []  # nobody shares a rated perfume with this member
        theirs = self.rated_by(int(best.index[0]))
        reviewed = set(self.rated_by(member_id)["perfume_id"])
        liked = theirs[(theirs["score"] > 0) & ~theirs["perfume_id"].isin(reviewed)]
        return [int(p) for p in liked["perfume_id"].head(n)]

    # ------------------------------------------------------------- item-based

    def similar_perfumes(self, perfume_id: int, n: int = 20) -> pd.Series:
        """The n perfumes rated most like this one."""
        i = self._perfume_row(perfume_id)
        sims = (self._by_perfume @ self._by_perfume[i].T).toarray().ravel()
        order = np.argsort(-sims)
        top = order[order != i][:n]  # not itself
        return pd.Series(sims[top], index=self.perfume_ids[top], name="similarity")

    # --------------------------------------------------------------- combined

    def recommend(self, member_id: int, n_favourites: int = 3, n_each: int = 3) -> pd.DataFrame:
        """The combined recommender (for_biggest_reviewers in the notebook).

        Tries the user-based recommender first. If it finds nothing, takes the
        member's favourite perfumes and suggests the most similar to each.
        Returns perfume_id, perfume_name, designer, and why it was picked.
        """
        picks = self.recommend_from_similar_member(member_id)
        if picks:
            out = self.describe(picks)
            out["reason"] = "liked by the most similar member"
            return out

        mine = self.rated_by(member_id)
        reviewed = set(mine["perfume_id"])
        favourites = mine.loc[mine["score"] > 0, "perfume_id"].head(n_favourites)
        frames = []
        for fav in favourites:
            similar = self.similar_perfumes(int(fav), n=n_each + len(reviewed))
            similar = similar[~similar.index.isin(reviewed)].head(n_each)
            out = self.describe(list(similar.index))
            out["reason"] = f"similar to {self.perfumes.loc[fav, 'perfume_name']}"
            frames.append(out)
        if not frames:
            return pd.DataFrame(columns=["perfume_id", "perfume_name", "designer", "reason"])
        return pd.concat(frames, ignore_index=True)
