"""
The perfume concierge: a chat that answers free-text perfume requests.

Each request takes two model calls:

    1. plan     the model turns the request into a JSON plan (planner.py)
    2. retrieve plain Python: filters + card search, or the cosine recommenders
    3. answer   the model writes picks, using only the retrieved cards

Run it (from the repo root):

    uv run python -m perfume_recommender.concierge DATA_DIR --debug

--debug prints the plan and the picks before each answer.

Pick the chat model with LLM_PROVIDER / LLM_MODEL / LLM_BASE_URL (see llm.py).
Needs card_embeddings.npz in DATA_DIR (run `cards build` first). Uses
llm_scores.parquet, if present, for the cosine recommenders and review picks.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from perfume_recommender.llm import LLM, LLMError, Message, from_env
from perfume_recommender.planner import Plan, make_plan
from perfume_recommender.recommenders import Recommender, ratings_table
from perfume_recommender.search import Index

WELCOME = """\
Hi! I'm your perfume concierge. Tell me what you're after: an occasion, a \
season, notes you love or hate, or a perfume you want more of.

Heads up: my knowledge is a Fragrantica snapshot from spring 2019. I don't \
know prices, where to buy, or anything released after 2019."""

SCOPE_REPLY = """\
Sorry, I can't help with that one. My data is a Fragrantica snapshot from \
spring 2019, so I don't know prices, shops, or anything released after 2019. \
I can help with notes, seasons, occasions, longevity, and what reviewers \
thought."""

ANSWER_PROMPT = """\
You are a friendly perfume concierge. Answer the user's latest request using \
only the perfumes and reviews given in <perfumes> and <reviews>.

- Recommend 3 to 5 perfumes unless the user asked for a different number or \
asked about one perfume.
- For each pick: name and brand, then one or two short lines on why it fits \
the user's own words. Use only facts from its card or the reviews.
- Never name a perfume that is not in <perfumes>.
- If <notes> says something the user should know (a rule removed many \
perfumes, a perfume wasn't found, price isn't known), say it in one short line.
- The data is from spring 2019. Never guess prices or newer releases.
- Keep it short and easy to scan. No preamble."""

MAX_HISTORY_MESSAGES = 6
REVIEWS_SHOWN = 8  # best and worst each, for "about this perfume" questions
REVIEW_WORDS = 120


@dataclass
class Turn:
    """Everything one request produced, for display and for checks."""

    request: str
    plan: Plan | None
    picks: pd.DataFrame
    answer: str
    notes: list[str] = field(default_factory=list)


class Concierge:
    def __init__(
        self,
        llm: LLM,
        index: Index,
        recommender: Recommender | None = None,
        reviews: pd.DataFrame | None = None,
    ) -> None:
        """reviews: review_id, perfume_id, review, and llm_score if available."""
        self.llm = llm
        self.index = index
        self.recommender = recommender
        self.reviews = reviews
        self.history: list[Message] = []

    @classmethod
    def load(cls, data_dir: Path, llm: LLM | None = None) -> Concierge:
        index = Index.load(data_dir)
        reviews = pd.read_parquet(data_dir / "reviews.parquet")
        recommender = None
        scores_path = data_dir / "llm_scores.parquet"
        if scores_path.exists():
            scores = pd.read_parquet(scores_path)
            recommender = Recommender(ratings_table(reviews, scores), index.cards)
            reviews = reviews.merge(scores, on="review_id", how="left")
        return cls(llm or from_env(), index, recommender, reviews)

    # ------------------------------------------------------------- retrieve

    def _resolve(self, names: list[str], notes: list[str]) -> list[int]:
        ids = []
        for name in names:
            pid = self.index.find_perfume(name)
            if pid is None:
                notes.append(f"Couldn't find a perfume called {name!r} in the 2019 data.")
            else:
                ids.append(pid)
        return ids

    def _ratings_similarity(self, perfume_ids: list[int]) -> pd.Series | None:
        if self.recommender is None:
            return None
        found = []
        for pid in perfume_ids:
            try:
                found.append(self.recommender.similar_perfumes(pid, n=100))
            except KeyError:  # no reviews: card similarity alone
                continue
        if not found:
            return None
        return pd.concat(found, axis=1).fillna(0).mean(axis=1)

    def _review_lines(self, perfume_id: int) -> str:
        if self.reviews is None:
            return ""
        mine = self.reviews[self.reviews["perfume_id"] == perfume_id]
        if "llm_score" in mine:
            mine = mine.sort_values("llm_score", ascending=False)
            mine = pd.concat([mine.head(REVIEWS_SHOWN), mine.tail(REVIEWS_SHOWN)]).drop_duplicates(
                "review_id"
            )
        else:
            mine = mine.sample(min(len(mine), 2 * REVIEWS_SHOWN), random_state=0)
        lines = []
        for row in mine.itertuples():
            words = str(row.review).split()
            text = " ".join(words[:REVIEW_WORDS]) + (" ..." if len(words) > REVIEW_WORDS else "")
            score = getattr(row, "llm_score", None)
            tag = f' liked="{score:+.1f}"' if score is not None and pd.notna(score) else ""
            lines.append(f"<review{tag}>{text}</review>")
        return "\n".join(lines)

    def retrieve(self, plan: Plan, request: str) -> tuple[pd.DataFrame, str, list[str]]:
        """Picks, extra review text, and notes for the answer."""
        notes: list[str] = []
        extra = ""
        empty = self.index.cards.iloc[0:0]
        if plan.cannot_answer:
            notes.append(f"The data can't answer this part: {plan.cannot_answer}.")
        if plan.filters.year_min is not None or plan.filters.year_max is not None:
            notes.append("Launch year is unknown for 45% of perfumes; those were left out.")

        if plan.intent == "about_perfume":
            ids = self._resolve(plan.perfumes[:1], notes)
            if not ids:
                return empty, extra, notes
            extra = self._review_lines(ids[0])
            return self.index.cards[self.index.cards["perfume_id"] == ids[0]], extra, notes

        if plan.intent == "for_member":
            if self.recommender is None or plan.member_id is None:
                notes.append("Member picks need a member id and llm_scores.parquet.")
                return empty, extra, notes
            try:
                ids = [int(p) for p in self.recommender.recommend(plan.member_id)["perfume_id"]]
            except KeyError:
                notes.append(f"Member {plan.member_id} has no rated reviews.")
                return empty, extra, notes
            return self.index.cards.set_index("perfume_id").loc[ids].reset_index(), extra, notes

        if plan.intent == "similar_to":
            ids = self._resolve(plan.perfumes, notes)
            if ids:
                picks = self.index.similar_to(ids, plan.filters, self._ratings_similarity(ids))
                anchors = ", ".join(self.index.card(i)["perfume_name"] for i in ids)
                notes.append(f"Picks are similar to: {anchors}.")
                return picks, extra, notes
            # Nothing found: fall back to a plain search.

        picks = self.index.search(plan.query or request, plan.filters)
        if picks.empty:
            notes.append("No perfume in the data matches every rule in this request.")
        return picks, extra, notes

    # --------------------------------------------------------------- answer

    def ask(self, request: str) -> Turn:
        try:
            plan = make_plan(self.llm, request, self.history)
        except LLMError as error:
            return Turn(
                request, None, self.index.cards.iloc[0:0], f"Sorry, I got confused ({error})."
            )

        if plan.intent == "out_of_scope":
            turn = Turn(request, plan, self.index.cards.iloc[0:0], SCOPE_REPLY)
        else:
            picks, extra, notes = self.retrieve(plan, request)
            cards = "\n\n".join(f"<card>\n{t}\n</card>" for t in picks["card_text"])
            content = (
                f"<request>{request}</request>\n\n<notes>\n{chr(10).join(notes)}\n</notes>\n\n"
                f"<perfumes>\n{cards}\n</perfumes>\n\n<reviews>\n{extra}\n</reviews>"
            )
            try:
                answer = self.llm.complete(ANSWER_PROMPT, [*self.history, Message("user", content)])
            except LLMError as error:
                answer = f"Sorry, I couldn't write an answer ({error})."
            turn = Turn(request, plan, picks, answer, notes)

        self.history += [Message("user", request), Message("assistant", turn.answer)]
        self.history = self.history[-MAX_HISTORY_MESSAGES:]
        return turn


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--debug", action="store_true", help="show the plan and the picks")
    args = parser.parse_args(argv)

    concierge = Concierge.load(args.data_dir)
    print(f"[model: {concierge.llm.name}]\n")
    print(WELCOME)
    while True:
        try:
            request = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if request.lower() in {"quit", "exit", "q"}:
            break
        if not request:
            continue
        turn = concierge.ask(request)
        if args.debug and turn.plan is not None:
            print(f"\n[plan] {turn.plan.model_dump_json(exclude_defaults=True)}")
            print(f"[picks] {turn.picks['perfume_name'].tolist()}")
        print(f"\nconcierge> {turn.answer}")


if __name__ == "__main__":
    main()
