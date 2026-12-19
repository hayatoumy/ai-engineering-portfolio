# Perfume recommender chatbot

A chatbot that recommends perfumes from a plain-language prompt.

## Builds on

- **Recommender model:** my earlier project, [hayatoumy/recommender_system](https://github.com/hayatoumy/recommender_system).
- **Data:** my Fragrantica data, scraped in 2019 for that project. Not committed here (too large).

## What's here

- `src/perfume_recommender/fragrantica_parser.py`: the fixed parser. It replaces
  `building_up/fragrantica_library.py` from the old repo and turns the saved pages into
  clean `perfumes` and `reviews` tables.
