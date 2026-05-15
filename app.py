"""
What's That Game Called? — Gradio app (Step 3).

Run locally:
    python app.py

Deploy to HuggingFace Spaces:
    1. Push this repo to a new HF Space (SDK: Gradio).
    2. Add PINECONE_API_KEY and GROQ_API_KEY as Space Secrets
       (Settings → Variables and secrets).
    3. The Space will install requirements.txt and launch automatically.

Prerequisites:
    • Run process_kaggle.py + build_index.py once locally to populate Pinecone.
    • The Pinecone index persists — no re-indexing needed after deployment.
"""

import gradio as gr

from recommender import load_recommender, recommend

# ── load the RAG chain once at startup ────────────────────────────────────────
print("🎲  Loading What's That Game Called? …")
chain = load_recommender()
print("✅  Ready!\n")


# ── response builder ──────────────────────────────────────────────────────────

def chat(message: str, history: list[list[str]]) -> str:
    if not message.strip():
        return "Please describe what kind of board game you're looking for! 🎲"

    answer, sources = recommend(message, chain)

    # Append retrieved candidates as a collapsible reference table
    if sources:
        rows = []
        for s in sources:
            title   = s.get("title", "Unknown")
            url     = s.get("bgg_url", "#")
            rating  = s.get("avg_rating", "N/A")
            rank    = s.get("bgg_rank",   "N/A")
            time_   = s.get("playing_time", "N/A")
            players = f"{s.get('min_players','?')}–{s.get('max_players','?')}"
            rows.append(f"| [{title}]({url}) | ⭐ {rating} | #{rank} | {players}p | {time_} min |")

        table = (
            "\n\n---\n"
            "**Candidates retrieved from vector search:**\n\n"
            "| Game | Rating | BGG Rank | Players | Time |\n"
            "|------|--------|----------|---------|------|\n"
            + "\n".join(rows)
        )
        return answer + table

    return answer


# ── Gradio UI ─────────────────────────────────────────────────────────────────

DESCRIPTION = """
Describe the board game you're thinking of — or the kind of game you want to play —
and I'll search **20,000+ BoardGameGeek titles** using semantic search + Llama 3.1 8B.
"""

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.ChatInterface(
        fn=chat,
        title="🎲 What's That Game Called?",
        description=DESCRIPTION,
        examples=[
            "A cooperative game for 4 players with lots of strategy",
            "Something fun and quick for family game night with young kids",
            "A complex deck-building game with high replayability",
            "A 2-player game with bluffing and hidden information",
            "An epic fantasy adventure game with a strong story",
            "A lightweight social deduction game for 6–10 people",
            "That game where you raise or breed pigs",
            "A worker placement game about the Renaissance",
        ],
        submit_btn="🔍 Find Games",
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
