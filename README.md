---
title: What's That Game Called?
emoji: 🎲
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
python_version: "3.11"
---

# [🎲 What's That Game Called?](https://huggingface.co/spaces/yueyvettehao/BoardGameFinder)


A conversational board game recommender powered by Retrieval-Augmented Generation (RAG).
Describe what you're in the mood for — or a game you half-remember — and it finds the best
matches from **20,000+ BoardGameGeek titles**.

> **Live demo:** [🎲 What's That Game Called?](https://huggingface.co/spaces/yueyvettehao/BoardGameFinder)

---

## What it does

Type something like *"a cooperative game for 4 players that takes about an hour"* or
*"that game where you raise pigs"* and the app will:

1. Embed your query using a local sentence-transformer model
2. Run a cosine similarity search over 20,000+ board games stored in Pinecone
3. Feed the top candidates to Llama 3.1 8B (via Groq), which picks the best matches and explains why
4. Display the recommendations alongside a ranked candidate table with BGG links

---

## Tech Stack

| Layer | Tool | Notes |
|---|---|---|
| Data | Kaggle BGG dataset | ~20,000 games with mechanics, categories, ratings |
| Embeddings | `BAAI/bge-base-en-v1.5` | Runs locally via sentence-transformers |
| Vector store | Pinecone serverless | Cloud-hosted, persists across deployments |
| LLM | Llama 3.1 8B (`llama-3.1-8b-instant`) | Via Groq API |
| Orchestration | LangChain LCEL | Retrieval + prompt + generation in one chain |
| UI | Gradio `ChatInterface` | Conversational interface with example prompts |
| Hosting | HuggingFace Spaces | Auto-deploys from repo |

---

## Architecture

```
User query
    │
    ▼  embed locally (BAAI/bge-base-en-v1.5, 768-dim, cosine-normalized)
    │
    ▼  Pinecone similarity search → top-7 candidates
    │
    ▼  LangChain stuffs candidates into Llama 3.1 prompt
    │
    ▼  Llama 3.1 8B (Groq API) → picks best matches, explains each
    │
    ▼  Gradio displays answer + candidate table with BGG links
```

The embedding model runs locally at query time (no API quota consumed).
The Pinecone index is built once offline and queried at runtime — no re-indexing on deployment.

---

## Project Structure

```
├── config.py            # Central settings: models, Pinecone index, retrieval k
├── process_kaggle.py    # Step 1: merge Kaggle CSVs → data/games.json
├── build_index.py       # Step 2: embed all games, upsert to Pinecone (run once)
├── recommender.py       # RAG chain: embeddings → Pinecone retrieval → Llama 3.1 8B (Groq)
├── app.py               # Gradio ChatInterface
├── requirements.txt     # pip dependencies (used by HuggingFace Spaces)
├── environment.yml      # Conda environment (local development)
├── .env.example         # API key template — copy to .env and fill in
└── data/
    ├── games.json       # Processed game data, committed to repo
    └── kaggle_cache/    # Raw Kaggle downloads, git-ignored
```

---

## Local Setup

### 1. Install dependencies

With conda (recommended):
```bash
conda env create -f environment.yml
conda activate boardgame
```

Or with pip:
```bash
pip install -r requirements.txt
```

### 2. Add API keys

```bash
cp .env.example .env
```

Edit `.env` and fill in:
```
PINECONE_API_KEY=...   # https://app.pinecone.io
GROQ_API_KEY=...       # https://console.groq.com
```

### 3. Build the Pinecone vector index

```bash
python build_index.py
```

This runs **once**. It downloads the embedding model (~440 MB, cached afterwards), embeds all
20,000+ games, and upserts them into Pinecone. Takes around 15–30 minutes. The index persists
in Pinecone indefinitely — you never need to re-run this after deployment.

If you want to refresh the underlying game data first:
```bash
# Download CSVs from Kaggle:
# https://www.kaggle.com/datasets/threnjen/board-games-database-from-boardgamegeek
# Place them in data/kaggle_cache/, then:
python process_kaggle.py   # regenerates data/games.json
python build_index.py      # re-indexes into Pinecone
```

### 4. Run locally

```bash
python app.py
# Opens locally
```

---

## Deploying to HuggingFace Spaces

1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces) — SDK: **Gradio**
2. Push this repo (`data/games.json` and all code are committed; Kaggle CSVs are not)
3. Add your keys as **Space Secrets** (Settings → Variables and secrets → New secret):
   - `PINECONE_API_KEY`
   - `GROQ_API_KEY`
   > ⚠️ Do **not** push `.env` — it is git-ignored. Add secrets only via the HF Spaces UI.
4. HF Spaces auto-installs `requirements.txt` and launches `app.py`

Cold start (embedding model load + Pinecone connection) takes ~30 seconds on first request.
Subsequent queries are fast.

---

## Notes on data and search quality

The Kaggle dataset ([karnikakapoor](https://www.kaggle.com/code/karnikakapoor/board-games-analysis) and [mrpantherson](https://www.kaggle.com/datasets/mrpantherson/board-game-data)) contains structured metadata (title, mechanics, categories, player count,
playing time, complexity, BGG rating) but no free-text game descriptions. To compensate,
`build_index.py` enriches each game's embedding text with natural-language labels derived from
the structured fields — e.g. *"large group party game"*, *"quick filler"*, *"very heavy expert-level"*
— so that conversational queries match semantically even without descriptions.
