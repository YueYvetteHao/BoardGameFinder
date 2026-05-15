"""
Configuration for the Board Game Recommender.
"""

# ── Pinecone (cloud vector store) ─────────────────────────────────────────────
PINECONE_INDEX_NAME = "boardgames"
PINECONE_CLOUD      = "aws"
PINECONE_REGION     = "us-east-1"

# ── Embedding model (runs locally — free, no API quota) ───────────────────────
# BAAI/bge-base-en-v1.5 produces 768-dim cosine-normalised vectors
EMBEDDING_MODEL     = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIMENSION = 768

# ── LLM (Groq — free tier) ───────────────────────────────────────────────────
LLM_MODEL      = "llama-3.1-8b-instant"
MAX_NEW_TOKENS = 512
TEMPERATURE    = 0.6

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K = 7   # candidates fetched from Pinecone per query

# ── Paths ─────────────────────────────────────────────────────────────────────
GAMES_FILE       = "data/games.json"
KAGGLE_CACHE_DIR = "data/kaggle_cache"
