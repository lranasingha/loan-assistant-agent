"""
Ingest Script — Entry point for the Knowledge Base ingestion pipeline.

Run this script to load, chunk, embed, and store all documents
from the `agent_data/` directory into ChromaDB.

Usage:
    .venv/bin/python -m app.ingestion.ingest

Or with custom paths:
    KNOWLEDGE_BASE_DIR=./my_docs CHROMA_PERSIST_DIR=./my_db .venv/bin/python -m app.ingestion.ingest
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.ingestion.loader import load_directory
from app.ingestion.splitter import split_documents
from app.ingestion.vector_store import add_documents_to_store, get_vector_store

# ─────────────────────────────────────────────────────────
# Logging: human-readable output while the script runs
# ─────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def run_ingestion(
    knowledge_base_dir: Path,
    chroma_persist_dir: Path,
    embedding_model: str,
    ollama_base_url: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> None:
    """
    Orchestrate the full ingestion pipeline.

    Steps:
      1. Load all supported files from knowledge_base_dir
      2. Split each document into overlapping chunks
      3. Connect to (or create) the Chroma vector store
      4. Embed all chunks using the Ollama embedding model
      5. Persist everything to disk

    Args:
        knowledge_base_dir: Directory containing .txt / .html knowledge files.
        chroma_persist_dir: Where Chroma will write its database files.
        embedding_model:    Ollama model name for generating embeddings.
        ollama_base_url:    URL of the Ollama service.
        chunk_size:         Max characters per chunk.
        chunk_overlap:      Characters of overlap between consecutive chunks.
    """
    logger.info("═══════════════════════════════════════════")
    logger.info("  Loan Assistant — Knowledge Base Ingestion")
    logger.info("═══════════════════════════════════════════")
    logger.info("Source directory : %s", knowledge_base_dir)
    logger.info("Vector store     : %s", chroma_persist_dir)
    logger.info("Embedding model  : %s", embedding_model)

    # ── Step 1: Load ──────────────────────────────────────
    logger.info("\n[1/4] Loading documents...")
    documents = load_directory(knowledge_base_dir)
    if not documents:
        logger.error("No documents found in '%s'. Aborting.", knowledge_base_dir)
        sys.exit(1)
    logger.info("Loaded %d document(s).", len(documents))

    # ── Step 2: Split ─────────────────────────────────────
    logger.info("\n[2/4] Splitting into chunks...")
    chunks = split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    logger.info("Produced %d chunk(s).", len(chunks))

    # Show a preview of the first chunk so the user can verify
    if chunks:
        sample = chunks[0]
        logger.info(
            "\n  Preview — Chunk 0:\n"
            "  Metadata : %s\n"
            "  Content  : %.120s...",
            sample.metadata,
            sample.page_content,
        )

    # ── Step 3: Connect to vector store ───────────────────
    logger.info("\n[3/4] Connecting to Chroma vector store...")
    chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    store = get_vector_store(
        persist_dir=chroma_persist_dir,
        embedding_model=embedding_model,
        ollama_base_url=ollama_base_url,
    )

    # ── Step 4: Embed + persist ────────────────────────────
    logger.info("\n[4/4] Embedding and persisting chunks (this may take a minute)...")
    add_documents_to_store(store, chunks)

    logger.info("\n✅ Ingestion complete. %d chunks stored in Chroma.", len(chunks))


def main() -> None:
    """Load config from environment and kick off ingestion."""
    load_dotenv()

    knowledge_base_dir = Path(os.getenv("KNOWLEDGE_BASE_DIR", "./agent_data"))
    chroma_persist_dir = Path(os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db"))
    embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    run_ingestion(
        knowledge_base_dir=knowledge_base_dir,
        chroma_persist_dir=chroma_persist_dir,
        embedding_model=embedding_model,
        ollama_base_url=ollama_base_url,
    )


if __name__ == "__main__":
    main()
