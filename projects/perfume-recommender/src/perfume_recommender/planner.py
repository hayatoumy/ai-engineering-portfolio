"""
Turn a free-text request into a search plan (JSON), with the chat model.

The plan says what kind of request it is, the hard rules to apply, and a short
"vibe" text to search the cards with. Code, not the model, does the search.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from perfume_recommender.llm import LLM, Message
from perfume_recommender.search import Filters

Intent = Literal["search", "similar_to", "about_perfume", "for_member", "out_of_scope"]


class Plan(BaseModel):
    intent: Intent = Field(
        description=(
            "search: find perfumes matching a description. "
            "similar_to: perfumes like ones the user names or loves. "
            "about_perfume: questions about one named perfume (what it smells like, "
            "what people think, complaints). "
            "for_member: picks for a Fragrantica member id. "
            "out_of_scope: only things the data cannot answer (price, where to buy, "
            "launches after 2019) or not about perfume."
        )
    )
    perfumes: list[str] = Field(
        default_factory=list,
        description="Perfume names the user mentions, with brand if given, e.g. 'Sauvage Dior'",
    )
    member_id: int | None = None
    filters: Filters = Field(default_factory=Filters)
    query: str = Field(
        default="",
        description=(
            "Short English text describing the scent, mood and occasion wanted, used "
            "for meaning-based search. Leave out the hard rules already in filters."
        ),
    )
    cannot_answer: str | None = Field(
        default=None,
        description="Part of the request the data cannot answer (e.g. price), or null",
    )


SYSTEM_PROMPT = """\
You turn perfume requests into a search plan for a perfume recommender.

The data is a Fragrantica snapshot from spring 2019: 4,951 perfumes with notes, \
accords, gender, launch year (often unknown), perfumer, season and day/night \
votes, longevity and sillage votes, ratings, descriptions and reviews. There \
are no prices, no shops, nothing launched after 2019.

Rules:
- Put only must-haves in filters. "Vanilla but not too sweet" means \
include_notes=[vanilla] and "not too sweet" goes in query.
- "No oud", "nothing powdery" go in exclude_notes.
- "Unisex" means genders=["women and men"]. "For him" means ["men"], and add \
"women and men" only if the user says unisex is fine.
- "Long-lasting" means min_longevity="long lasting". "Beast mode" means \
min_longevity="very long lasting".
- Office or daytime suggests time_of_day="day". Date night or clubbing \
suggests "night".
- If the request has a part the data can't answer (price, cheaper, where to \
buy, 2020+ launches) but also something it can, keep the useful intent and \
put the rest in cannot_answer.
- Use earlier messages for follow-ups like "something lighter" or "more like \
the second one"."""


def make_plan(llm: LLM, request: str, history: list[Message] | None = None) -> Plan:
    """The plan for the latest request. `history` holds earlier turns."""
    messages = [*(history or []), Message("user", request)]
    return llm.structured(SYSTEM_PROMPT, messages, Plan)
