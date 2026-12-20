# Perfume recommender chatbot

A chatbot that recommends perfumes from a plain-language prompt.

## Builds on

- **Recommender model:** my earlier project, [hayatoumy/recommender_system](https://github.com/hayatoumy/recommender_system).
- **Data:** my Fragrantica data, scraped in 2019 for that project. Not committed here (too large).

## What's here

| File | What it does |
|---|---|
| `fragrantica_parser.py` | Fixed parser. Turns the saved pages into clean `perfumes` and `reviews` tables. Replaces `building_up/fragrantica_library.py` from the old repo. |
| `sentiment.py` | Scores each review from -1 (hated it) to 1 (loved it) with an LLM. Replaces VADER. |
| `recommenders.py` | User-based and item-based recommenders, plus the function that combines them. |
| `examples.py` | Example recommendations for a few members, like the old notebook. |
| `llm.py` | The chat model, swappable: Claude, or a local model on any OpenAI-compatible server (Ollama, LM Studio). |
| `cards.py` | One text card per perfume, plus LLM summaries of its reviews. |
| `search.py` | Hard filters (gender, season, notes to avoid, year, longevity...) plus local embedding search over the cards. |
| `planner.py` | Turns a chat request into a JSON search plan. |
| `concierge.py` | The chat: plan, search, answer. Uses the recommenders above for "like X" requests. |
| `eval/run_basic.py` | Basic checks: smoke test, hard rules, out-of-scope requests. |

All files are in `src/perfume_recommender/`. Tests are in `tests/` and make no API calls.

## How to run

Put `perfumes.parquet` and `reviews.parquet` in a folder outside the repo. Set `ANTHROPIC_API_KEY`.

```bash
DATA=/path/to/data/folder
uv sync --all-packages

# 1. Test on 1,000 reviews, side by side with VADER (~$0.02)
uv run python -m perfume_recommender.sentiment test $DATA

# 2. Score all reviews with the Batch API (~$5, up to 24 hours)
uv run python -m perfume_recommender.sentiment submit $DATA
uv run python -m perfume_recommender.sentiment status $DATA   # repeat until all "ended"
uv run python -m perfume_recommender.sentiment collect $DATA  # saves llm_scores.parquet

# 3. Recommendations (free; add --scores vader to compare)
uv run python -m perfume_recommender.examples $DATA
```

**Perfume concierge (chat):**

```bash
# 4. Review summaries: try 5 perfumes first (a few cents)
uv run python -m perfume_recommender.cards summaries-test $DATA

# 5. Summarise all perfumes with the Batch API (~$1.50, usually under an hour)
uv run python -m perfume_recommender.cards summaries-submit $DATA
uv run python -m perfume_recommender.cards summaries-status $DATA   # repeat until all "ended"
uv run python -m perfume_recommender.cards summaries-collect $DATA  # saves review_summaries.parquet

# 6. Build cards + embeddings (free, local; rerun if summaries change)
uv run python -m perfume_recommender.cards build $DATA

# 7. Chat. --debug shows the plan and the picks behind each answer
uv run python -m perfume_recommender.concierge $DATA --debug

# 8. Basic checks (~$1 with Claude)
uv run python projects/perfume-recommender/eval/run_basic.py $DATA
```

**Local chat model instead of Claude:**

```bash
LLM_PROVIDER=openai_compatible LLM_MODEL=qwen3:14b \
  uv run python -m perfume_recommender.concierge $DATA --debug
```

`LLM_BASE_URL` defaults to Ollama (`http://localhost:11434/v1`). Review summaries always use Claude Haiku.

## Log

### 1. Fixed the parser

- **Input:** 5,055 saved pages from 2019.
- **Output:** 4,951 perfumes and 331,320 reviews from about 44k members.
- **Fixes:** dedupes by Fragrantica id, keys perfumes by `perfume_id` (35 names are shared), drops placeholder dates.
- **Left out:** 70 error pages, listed for rescraping.

### 2. Swapped VADER for an LLM

- **Why:** VADER reads general mood, not the reviewer's verdict. On 20k reviews, 80% that said "headache", "scrubber" or "disappointed" still scored positive.
- **Model:** Claude Haiku 5.5, 20 reviews per request, JSON output.
- **Prompt rules:** judge the verdict, not the words. The latest update wins. Sarcasm counts as what the reviewer means.

**Test on 1,000 reviews:**

| | VADER | LLM |
|---|---|---|
| Scored positive | 90% | 61% |
| Scored negative | 8% | 25% |

- **Correlation between the two:** 0.46.
- **Top 5 disagreements:** the LLM was right on all 5. For example, "CK Free sucks" scored VADER +1.00 and LLM -1.00.

**Full run (Batch API, half price):**

- **Scored:** 331,319 of 331,320 reviews. 0 errored requests. 1 review missing.
- **Cost:** about $5 (estimate from text length).
- **Saved** to `llm_scores.parquet`, so scoring never runs twice.

### 3. Rebuilt the recommenders

Same logic as the notebook, changed to work at full size:

- **Memory:** similarity is computed only for the member asked about. A full 44k x 44k table would need about 15 GB.
- **Speed:** the rating matrix is built once, not on every call.
- **Fewer picks:** user-based returns the top 10, not every liked perfume.
- **Fallback:** uses only perfumes the member liked, and skips ones they already reviewed.

**Real output with LLM scores:**

```
Using LLM scores. 44,119 members, 4,765 perfumes.

=== Member 1020788 (119 perfumes rated) ===
Their top 3: Egoiste, Armani Code, Jubilation for Men
     perfume_name designer                           reason
Green Irish Tweed    Creed liked by the most similar member

=== Member 38474 (5 perfumes rated) ===
Their top 3: Euphoria, Coco Mademoiselle, Kenzo Amour
               perfume_name       designer                       reason
   Euphoria Eau de Toilette   Calvin Klein          similar to Euphoria
               Crystal Noir        Versace          similar to Euphoria
       Chance Eau de Parfum         Chanel similar to Coco Mademoiselle
            Hypnotic Poison Christian Dior       similar to Kenzo Amour
   ...

=== Member 476769 (2 perfumes rated) ===
Their top 3: Sensuous, Very Estee
No recommendations (this member liked nothing).
```

## Known issues (next fixes)

- **Heavy reviewers get 1 pick.** With VADER they got about 10. The LLM is stricter, so the most similar member has fewer liked perfumes left to suggest.
- **"Liked nothing" members get no picks.** They need a fallback, such as the top-rated perfumes overall.
- **Confusing label.** "Their top 3" shows even when the member liked none of them.
- **186 perfumes have no reviews.** They're not in the rating matrix, so these recommenders can't suggest them.

## Next: recommend from a plain-language prompt

Planned, not built yet. A customer types what they want, for example:

- "a perfume for a summer evening party"
- "something like Givenchy's Hot Couture but cheaper"

The LLM matches the prompt to perfume traits in `perfumes.parquet`: accords, notes, seasons, day/night, longevity, sillage, gender, and rating. That also covers the 186 perfumes with no reviews.

- **Missing data:** the data has no price column. "Cheaper" needs price data from somewhere else.

## Embedding model (concierge search)

**Default:** `ibm-granite/granite-embedding-small-english-r2` (IBM). Runs locally through fastembed. Nothing is sent anywhere.

**Why this one:**

- **Reads long cards.** It takes up to 8,192 tokens. Some perfume cards (long description + review summary) pass 512 tokens, and 512-token models cut off the end, where the review summary sits.
- **Small and fast.** 180 MB, 384 numbers per card, runs on a laptop CPU.
- **English, made for search.**

**Alternatives** (all work with fastembed):

| Model | Maker | Size | Max text |
|---|---|---|---|
| **ibm-granite/granite-embedding-small-english-r2** (default) | IBM (US) | 180 MB | 8,192 tokens |
| snowflake/snowflake-arctic-embed-s | Snowflake (US) | 130 MB | 512 tokens |
| google/embeddinggemma-300m | Google (US) | 1.2 GB | 2,048 tokens |
| nomic-ai/nomic-embed-text-v1.5 | Nomic (US) | 520 MB | 8,192 tokens |
| BAAI/bge-small-en-v1.5 | BAAI (China) | 67 MB | 512 tokens |

**To switch**, set `EMBED_MODEL` when building the cards:

```bash
EMBED_MODEL=snowflake/snowflake-arctic-embed-s uv run python -m perfume_recommender.cards build $DATA
```

The model name is saved with the embeddings, so the chat uses the same one automatically.
