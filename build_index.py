"""
Step 2 – Build the Pinecone vector index from Kaggle data.

Run ONCE locally after process_kaggle.py has produced data/games.json:

    python process_kaggle.py   # merge CSVs → data/games.json
    python build_index.py      # embed + upsert → Pinecone

The index persists in Pinecone — the deployed HF Space only reads from it.
Requires PINECONE_API_KEY in .env (or env vars).
"""

import json
import os
import time

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

from config import (
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    GAMES_FILE,
    PINECONE_CLOUD,
    PINECONE_INDEX_NAME,
    PINECONE_REGION,
)

load_dotenv()

# ── document builder ──────────────────────────────────────────────────────────

def _player_label(min_p: int, max_p: int) -> str:
    if max_p >= 10:
        return "large group party game"
    if max_p >= 5:
        return "group game"
    if max_p == 2 and min_p == 2:
        return "two-player game"
    if min_p == 1:
        return "solo or small group game"
    return "small group game"


def _time_label(minutes: int) -> str:
    if minutes <= 20:
        return "quick filler"
    if minutes <= 60:
        return "medium-length"
    if minutes <= 120:
        return "long game"
    return "epic heavyweight game"


def _weight_label(complexity: float) -> str:
    if complexity < 2.0:
        return "easy, beginner-friendly"
    if complexity < 3.0:
        return "medium complexity"
    if complexity < 4.0:
        return "complex, heavy game"
    return "very heavy, expert-level"


def build_document(game: dict) -> Document:
    """
    Convert one game dict into a LangChain Document for embedding.

    Because the Kaggle data has no free-text descriptions, we enrich the
    structured fields with natural-language labels so the BGE embeddings can
    match conversational queries (e.g. "quick game for two" or "raise pigs").
    """
    categories = ", ".join(game.get("categories", [])) or "N/A"
    mechanics  = ", ".join(game.get("mechanics",  [])) or "N/A"

    try:
        min_p = int(float(game.get("min_players", 2)))
        max_p = int(float(game.get("max_players", 4)))
        p_label = _player_label(min_p, max_p)
    except (ValueError, TypeError):
        min_p, max_p, p_label = "?", "?", ""

    try:
        pt = int(float(game.get("playing_time", 60)))
        t_label = _time_label(pt)
    except (ValueError, TypeError):
        pt, t_label = "N/A", ""

    try:
        cx = float(game.get("complexity", 0))
        w_label = _weight_label(cx)
    except (ValueError, TypeError):
        cx, w_label = "N/A", ""

    text = (
        f"Title: {game['title']}\n"
        f"Year published: {game.get('year', 'N/A')}\n"
        f"Categories: {categories}\n"
        f"Mechanics: {mechanics}\n"
        f"Players: {min_p}–{max_p} ({p_label})\n"
        f"Playing time: {pt} minutes ({t_label})\n"
        f"Complexity (1–5): {cx} ({w_label})\n"
        f"BGG rating: {game.get('avg_rating', 'N/A')} / 10\n"
        f"BGG rank: #{game.get('bgg_rank', 'N/A')}\n"
        f"Minimum age: {game.get('min_age', 'N/A')}\n"
    )

    metadata = {
        "game_id":      str(game["id"]),
        "title":        game["title"],
        "year":         str(game.get("year",         "N/A")),
        "categories":   categories,
        "mechanics":    mechanics,
        "min_players":  str(game.get("min_players",  "N/A")),
        "max_players":  str(game.get("max_players",  "N/A")),
        "playing_time": str(game.get("playing_time", "N/A")),
        "avg_rating":   str(game.get("avg_rating",   "N/A")),
        "complexity":   str(game.get("complexity",   "N/A")),
        "bgg_rank":     str(game.get("bgg_rank",     "N/A")),
        "bgg_url":      f"https://boardgamegeek.com/boardgame/{game['id']}",
    }

    return Document(page_content=text, metadata=metadata)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    if not pinecone_api_key:
        raise EnvironmentError(
            "PINECONE_API_KEY not set. Copy .env.example → .env and fill in your key."
        )

    # ── load games ──
    print(f"📂  Loading games from {GAMES_FILE} …")
    with open(GAMES_FILE, "r", encoding="utf-8") as f:
        games = json.load(f)
    print(f"    {len(games):,} games loaded\n")

    # ── create/connect Pinecone index ──
    pc = Pinecone(api_key=pinecone_api_key)
    existing = [idx.name for idx in pc.list_indexes()]

    if PINECONE_INDEX_NAME not in existing:
        print(f"🌲  Creating Pinecone index '{PINECONE_INDEX_NAME}' …")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
            print("    Waiting for index to be ready …")
            time.sleep(3)
        print("    Index ready.\n")
    else:
        print(f"🌲  Pinecone index '{PINECONE_INDEX_NAME}' already exists — upserting.\n")

    # ── local embedding model ──
    print(f"🤖  Loading embedding model '{EMBEDDING_MODEL}' …")
    print("    (Downloads ~440 MB on first run; cached afterwards.)\n")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # required for BGE models
    )

    # ── build documents ──
    print("📄  Building LangChain documents …")
    documents = [build_document(g) for g in games]
    print(f"    {len(documents):,} documents built\n")

    # ── upsert in batches ──
    UPSERT_BATCH = 100
    print(f"⬆️   Upserting to Pinecone in batches of {UPSERT_BATCH} …")
    print("    (This takes ~15–30 min for 20k games. Go grab a coffee.)\n")

    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=pinecone_api_key,
    )

    for i in tqdm(range(0, len(documents), UPSERT_BATCH), desc="Upserting"):
        batch = documents[i : i + UPSERT_BATCH]
        vectorstore.add_documents(batch)
        time.sleep(0.2)

    print(f"\n✅  Indexed {len(documents):,} games → Pinecone '{PINECONE_INDEX_NAME}'")
    print("    Deploy app.py to HuggingFace Spaces and you're live. 🚀")


if __name__ == "__main__":
    main()
