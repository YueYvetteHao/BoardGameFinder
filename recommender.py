"""
Core recommendation logic — RAG chain built with LangChain Expression Language (LCEL).

Architecture
------------
  Query
    → BAAI/bge-base-en-v1.5 embeddings  (local sentence-transformers)
    → Pinecone vector store              (semantic retrieval, k=7)
    → Llama 3.1 8B via Groq             (free-tier inference)
    → LCEL chain                         (orchestration)
    → Gradio UI

Environment variables required (set in .env locally, or as HF Space Secrets):
    PINECONE_API_KEY
    GROQ_API_KEY        — free at https://console.groq.com
"""

import os

from dotenv import load_dotenv
from groq import Groq
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

from config import (
    EMBEDDING_MODEL,
    LLM_MODEL,
    MAX_NEW_TOKENS,
    PINECONE_INDEX_NAME,
    TEMPERATURE,
    TOP_K,
)

load_dotenv()

# ── prompt ────────────────────────────────────────────────────────────────────
# The prompt leans on mechanics/categories since the Kaggle data has no
# free-text descriptions.

PROMPT_TEMPLATE = """You are an enthusiastic and knowledgeable board game expert assistant.

The user is looking for a board game. You have retrieved the most semantically
similar candidates from a database of 20,000+ BoardGameGeek titles. Each
candidate includes the game title, categories, mechanics, player count, playing
time, and complexity rating.

Your task:
1. Read the user's request carefully.
2. From the candidates, select the 2–3 that best match what the user described.
3. For each selected game write:
   - **Title** (Year)
   - One sentence explaining why it fits the user's request, referencing its
     mechanics or theme.
   - Do NOT include any URLs or BGG links — links are shown separately in the table below.
4. If none of the candidates are a good match, say so honestly and suggest what
   the user could try searching for instead.
5. Keep the tone warm, friendly, and concise.

User request: {question}

Candidate games (retrieved from vector search):
{context}

Your recommendations:"""

PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=PROMPT_TEMPLATE,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _format_docs(docs) -> str:
    """Concatenate retrieved documents into a single context string."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


# ── chain factory ─────────────────────────────────────────────────────────────

def load_recommender():
    """
    Build and return a ready-to-use LCEL RAG chain.
    Call once at app startup.

    Returns a RunnableParallel that yields:
        {"result": str, "source_documents": list[Document]}
    """
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    groq_api_key     = os.getenv("GROQ_API_KEY")

    if not pinecone_api_key:
        raise EnvironmentError(
            "PINECONE_API_KEY is not set. "
            "Add it to .env locally or as a HuggingFace Space Secret."
        )
    if not groq_api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Get a free key at https://console.groq.com"
        )

    # ── embeddings (local) ──
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── Pinecone retriever ──
    vectorstore = PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=pinecone_api_key,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    # ── LLM (Groq — free tier, OpenAI-compatible) ──
    groq_client = Groq(api_key=groq_api_key)

    def _call_llm(prompt_value) -> str:
        text = prompt_value.text if hasattr(prompt_value, "text") else str(prompt_value)
        response = groq_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": text}],
            max_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
        )
        return response.choices[0].message.content

    llm = RunnableLambda(_call_llm)

    # ── LCEL chain ──
    # Run retrieval once, fan out to: (1) format docs for prompt, (2) keep raw docs for UI
    rag_chain = RunnableParallel(
        result=(
            RunnableParallel(
                context=retriever | RunnableLambda(_format_docs),
                question=RunnablePassthrough(),
            )
            | PROMPT
            | llm
        ),
        source_documents=retriever,
    )

    return rag_chain


# ── public interface ──────────────────────────────────────────────────────────

def recommend(query: str, chain) -> tuple[str, list[dict]]:
    """
    Run the RAG chain for a user query.

    Returns
    -------
    answer : str
        LLM-generated recommendation text.
    sources : list[dict]
        Metadata for each retrieved candidate (title, rating, bgg_url, …).
    """
    try:
        result  = chain.invoke(query)
        answer  = result.get("result", "").strip()
        sources = [doc.metadata for doc in result.get("source_documents", [])]
        return answer, sources
    except Exception as exc:
        return f"⚠️ Something went wrong: {exc}", []
