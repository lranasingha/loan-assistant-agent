"""
Vector Store interface for ChromaDB.

📚 HOW THIS WORKS (Coaching Note):
─────────────────────────────────────────────────────────────────────
A vector store is a specialised database that stores numbers — specifically
high-dimensional vectors (arrays of ~768 floating point numbers). Each
chunk of text gets converted to one of these vectors by the embedding model.

The magic: vectors that are SEMANTICALLY similar (i.e. meaning the same
thing) end up GEOMETRICALLY close to each other in this high-dimensional
space. So when a user asks "What documents do I need?", we convert
their question to a vector too, then search for the closest stored vectors.
This is fundamentally different from a keyword search (like CTRL+F) — it
works on MEANING, not exact words.

Chroma is our chosen vector store because:
  - It's file-based and runs entirely locally (no external server needed)
  - It persists data to disk so we don't re-embed documents on every restart
  - It has first-class Langchain integration
─────────────────────────────────────────────────────────────────────
"""

import logging
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

logger = logging.getLogger(__name__)

# The collection name groups related documents inside Chroma (like a table in SQL)
COLLECTION_NAME = "loan_knowledge_base"


def get_vector_store(
    persist_dir: str | Path,
    embedding_model: str = "nomic-embed-text",
    ollama_base_url: str = "http://localhost:11434",
) -> Chroma:
    """
    Get (or create) the Chroma vector store.

    📚 Note on persistence: Chroma saves all vectors to `persist_dir` on disk.
    If the directory already contains a Chroma database, it loads it. If not,
    it creates a fresh one. This means you only need to run the ingest script
    ONCE (or when your knowledge base changes).

    Args:
        persist_dir:      Directory where Chroma stores its data files.
        embedding_model:  Ollama model name used for embedding. Defaults to
                          'nomic-embed-text'.
        ollama_base_url:  The URL of the running Ollama server.

    Returns:
        A Chroma vector store instance ready for querying or adding docs.
    """
    embeddings = OllamaEmbeddings(
        model=embedding_model,
        base_url=ollama_base_url,
    )

    store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )

    logger.info(
        "Vector store ready at '%s' using model '%s'", persist_dir, embedding_model
    )
    return store


def add_documents_to_store(store: Chroma, chunks: list[Document]) -> None:
    """
    Embed and persist a list of document chunks into the Chroma vector store.

    📚 What happens here, step by step:
      1. Each chunk's text is sent to the Ollama `nomic-embed-text` model.
      2. The model returns a 768-dimensional vector for each chunk.
      3. Chroma stores both the vector AND the original text + metadata.
      4. Everything is written to disk in `persist_dir`.

    This function is idempotent-friendly: if you run it twice with the same
    documents you will get duplicates in Chroma. For production you'd add
    deduplication logic (e.g. hash-based IDs). We'll keep it simple for now.

    Args:
        store:  The Chroma instance returned by get_vector_store().
        chunks: List of Document chunks from the splitter.
    """
    logger.info("Embedding and storing %d chunks into Chroma...", len(chunks))
    store.add_documents(chunks)
    logger.info("Done. All chunks persisted.")
