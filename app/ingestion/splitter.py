"""
Document Splitter for the Knowledge Base Ingestion Pipeline.

📚 HOW THIS WORKS (Coaching Note):
─────────────────────────────────────────────────────────────────────
LLMs have a "context window" — a maximum number of tokens (roughly words)
they can process at once. Sending an entire 10-page document to the LLM
every time someone asks a question would be:
  1. Slow (more tokens = more processing time)
  2. Expensive (most LLM APIs charge per token)
  3. Inaccurate (LLMs lose focus in very long contexts — "lost in the middle" problem)

The solution is CHUNKING: we split each document into small, overlapping
segments (chunks). The overlap is essential — it prevents a sentence from
being cut in half at a chunk boundary, losing its meaning.

Example with chunk_size=200, chunk_overlap=30:
  ─────────────────[ chunk 1: tokens 0-200   ]─────────────────
                           ──────────[ chunk 2: tokens 170-370 ]──────────
                                              └─ 30 token overlap ┘

The RecursiveCharacterTextSplitter is Langchain's recommended default. It
tries to split at natural boundaries in order: paragraphs → sentences →
words → characters. It only falls back to brutal character splitting if
nothing else works, which keeps chunks semantically meaningful.
─────────────────────────────────────────────────────────────────────
"""

import logging
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Sensible defaults for a business document knowledge base.
DEFAULT_CHUNK_SIZE = 500     # characters (~100-125 tokens — well within model limits)
DEFAULT_CHUNK_OVERLAP = 50   # characters of overlap between consecutive chunks


def split_documents(
    documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """
    Split a list of Documents into smaller, overlapping chunks.

    Each chunk inherits all metadata from its parent document, plus two
    new fields added here:
      - chunk_index: The position of this chunk (0, 1, 2, ...) so we can
                     trace it back and display results in order.
      - total_chunks: How many chunks this document was split into.

    Args:
        documents:     List of Document objects from the loader.
        chunk_size:    Maximum number of characters per chunk.
        chunk_overlap: How many characters to overlap between chunks.

    Returns:
        List of smaller Document chunks, each with enriched metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try these separators in order — prefer natural boundaries
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []

    for doc in documents:
        raw_chunks = splitter.split_documents([doc])
        total = len(raw_chunks)

        for idx, chunk in enumerate(raw_chunks):
            # Enrich every chunk with traceability metadata
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["total_chunks"] = total
            all_chunks.append(chunk)

        logger.debug(
            "Split '%s' into %d chunks (size=%d, overlap=%d)",
            doc.metadata.get("source_file", "unknown"),
            total,
            chunk_size,
            chunk_overlap,
        )

    logger.info("Total chunks produced: %d", len(all_chunks))
    return all_chunks
