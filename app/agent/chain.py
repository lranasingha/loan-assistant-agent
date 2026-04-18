"""
RAG Chain — The core of the Business Loan Assistant agent.

📚 HOW RAG WORKS END-TO-END (Coaching Note):
─────────────────────────────────────────────────────────────────────
RAG stands for Retrieval-Augmented Generation. Here's exactly what
happens when a user asks "What documents do I need?":

  Step 1 — EMBED THE QUESTION
    The user's question is converted into a vector using the same
    nomic-embed-text model we used during ingestion. Embeddings of
    "what paperwork is required?" and "what documents do I need?" land
    very close to each other in vector space even though the words differ.

  Step 2 — RETRIEVE (Similarity Search)
    Chroma searches for the k=4 chunks whose vectors are closest to the
    question vector. These are the most semantically relevant passages.

  Step 3 — AUGMENT (Inject Context)
    The retrieved chunks are joined and injected into the system prompt as
    {context}. The LLM now sees grounded reference material.

  Step 4 — GENERATE
    The LLM (llama3.1:8b) reads the context and generates a grounded
    answer. Temperature=0 makes it deterministic and factual.

  Step 5 — RETURN
    We return both the answer text and the source documents so the user
    can see exactly where the information came from.

📚 LCEL — LangChain Expression Language
    Modern Langchain builds chains using the pipe operator (|), similar
    to Unix pipes. Each component receives the previous component's output:
        retriever | format_docs | prompt | llm | parser
    This makes the data flow explicit and easy to reason about.
─────────────────────────────────────────────────────────────────────
"""

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableParallel
from langchain_ollama import ChatOllama

from app.agent.prompt import LOAN_ASSISTANT_SYSTEM_PROMPT
from app.ingestion.vector_store import get_vector_store

load_dotenv()
logger = logging.getLogger(__name__)


def _format_docs(docs: list) -> str:
    """
    Join retrieved document chunks into a single context string.

    📚 Why join with double newline?
    The LLM reads this as one big block of text. Separating chunks clearly
    helps it distinguish where one passage ends and another begins, reducing
    the chance of mixing up facts from different sources.
    """
    return "\n\n".join(doc.page_content for doc in docs)


@lru_cache(maxsize=1)
def get_rag_chain():
    """
    Build and return the RAG chain (cached after first call).

    📚 Why lru_cache?
    Building the chain involves connecting to Ollama and opening the Chroma
    database. These are expensive operations. With @lru_cache(maxsize=1),
    Python calls this function once, caches the result, and reuses it for
    every subsequent /chat request — equivalent to a singleton pattern.

    Returns:
        A Langchain LCEL chain that accepts {"input": question} and returns
        {"answer": str, "context": list[Document]}.
    """
    chroma_persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db"))
    embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    llm_model = os.getenv("LLM_MODEL", "llama3.1:8b")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    logger.info(
        "Initialising RAG chain (LLM: %s, Embeddings: %s)", llm_model, embedding_model
    )

    # ── 1. Retriever: pull top-4 relevant chunks from Chroma ───────────
    store = get_vector_store(
        persist_dir=chroma_persist_dir,
        embedding_model=embedding_model,
        ollama_base_url=ollama_base_url,
    )
    retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    # ── 2. LLM: local llama3.1:8b via Ollama ───────────────────────────
    llm = ChatOllama(
        model=llm_model,
        base_url=ollama_base_url,
        temperature=0,   # 0 = deterministic / factual answers
    )

    # ── 3. Prompt template ─────────────────────────────────────────────
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", LOAN_ASSISTANT_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ]
    )

    # ── 4. LCEL chain (pipe notation) ──────────────────────────────────
    # RunnableParallel runs two branches in parallel from the raw {"input": question} dict:
    #   "context"      → extract question string, retrieve docs from Chroma
    #   "input"        → passthrough the question string unchanged for the prompt
    #   "chat_history" → passthrough the history array unchanged
    retrieval_chain = RunnableParallel(
        {
            "context": (lambda x: x["input"]) | retriever,
            "input": lambda x: x["input"],
            "chat_history": lambda x: x.get("chat_history", []),
        }
    )

    answer_chain = (
        {
            "context": lambda x: _format_docs(x["context"]),
            "input": lambda x: x["input"],
            "chat_history": lambda x: x["chat_history"],
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # Full chain: returns {"answer": str, "context": list[Document]}
    full_chain = retrieval_chain | RunnableParallel(
        {
            "answer": answer_chain,
            "context": lambda x: x["context"],
        }
    )

    logger.info("RAG chain ready.")
    return full_chain
