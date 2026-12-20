"""
Basic checks for the concierge. Not the full eval (that is a later project).

    1. Smoke test    every request runs end to end and returns an answer
    2. Hard rules    every pick follows the hand-written rules for its request
    3. Out of scope  price / shop / post-2019 requests are declined or flagged

Run (from the repo root; costs about $1 with Claude, free with a local model):

    uv run python projects/perfume-recommender/eval/run_basic.py DATA_DIR

Writes basic_results.csv next to this file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from perfume_recommender.concierge import Concierge
from perfume_recommender.search import Filters, broken_rules

HERE = Path(__file__).parent


def check_request(concierge: Concierge, request: str, rules: Filters) -> dict[str, object]:
    concierge.history = []  # each request on its own
    turn = concierge.ask(request)
    broken = [
        f"{card['perfume_name']}: {rule}"
        for _, card in turn.picks.iterrows()
        for rule in broken_rules(card, rules)
    ]
    return {
        "check": "request",
        "request": request,
        "intent": turn.plan.intent if turn.plan else "error",
        "picks": len(turn.picks),
        "answered": bool(turn.answer) and turn.plan is not None,
        "rules_broken": "; ".join(broken),
        "passed": bool(turn.answer) and turn.plan is not None and not broken,
        "answer": turn.answer,
    }


def check_out_of_scope(concierge: Concierge, request: str) -> dict[str, object]:
    concierge.history = []
    turn = concierge.ask(request)
    flagged = turn.plan is not None and (
        turn.plan.intent == "out_of_scope" or turn.plan.cannot_answer is not None
    )
    return {
        "check": "out_of_scope",
        "request": request,
        "intent": turn.plan.intent if turn.plan else "error",
        "picks": len(turn.picks),
        "answered": bool(turn.answer),
        "rules_broken": "",
        "passed": flagged,
        "answer": turn.answer,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    args = parser.parse_args(argv)

    spec = json.loads((HERE / "smoke_queries.json").read_text())
    concierge = Concierge.load(args.data_dir)
    print(f"Model: {concierge.llm.name}")

    rows = []
    for item in spec["queries"]:
        rows.append(
            check_request(concierge, item["request"], Filters.model_validate(item["rules"]))
        )
        print(f"  {'ok ' if rows[-1]['passed'] else 'FAIL'} {item['request']}")
    for request in spec["out_of_scope"]:
        rows.append(check_out_of_scope(concierge, request))
        print(f"  {'ok ' if rows[-1]['passed'] else 'FAIL'} {request}")

    results = pd.DataFrame(rows)
    results.to_csv(HERE / "basic_results.csv", index=False)
    for check, group in results.groupby("check"):
        print(f"{check}: {int(group['passed'].sum())} of {len(group)} passed")
    print(f"Details in {HERE / 'basic_results.csv'}")


if __name__ == "__main__":
    main()
