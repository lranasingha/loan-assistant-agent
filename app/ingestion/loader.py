"""
Document Loader for the Knowledge Base Ingestion Pipeline.

📚 HOW THIS WORKS (Coaching Note):
─────────────────────────────────────────────────────────────────────
When we ingest a file, we need to do three things:
  1. READ IT: Load the file contents (different parsers for different formats).
  2. CLEAN IT: For HTML, strip the tags so we only store human-readable text.
  3. TAG IT: Attach metadata (who wrote it, what format, when was it ingested).

Metadata is critical. When the LLM later retrieves chunks to answer a question,
the metadata tells us — and the user — WHERE the answer came from. This is how
we can display "Source: loan_products.txt" in the chat interface.

Supported formats so far:
  - .txt  → plain text
  - .html → HTML pages (Confluence exports, help centre pages, etc.)

To add a new format later (e.g. .pdf, .docx), simply add a new branch in
_load_by_extension() and return a list of Document objects.
─────────────────────────────────────────────────────────────────────
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────

def load_documents(file_path: Path) -> list[Document]:
    """
    Load a single file and return a list of Langchain Document objects.

    Each Document carries:
      - page_content: the cleaned text of the file
      - metadata: source_file, source_type, ingestion_date

    Args:
        file_path: Path to the file to load. Must be .txt or .html.

    Returns:
        A list of Document objects (usually one per file at this stage;
        splitting into chunks happens in splitter.py).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()
    logger.info("Loading file: %s (type: %s)", file_path.name, extension)

    docs = _load_by_extension(file_path, extension)

    # Stamp every document with common metadata
    ingestion_date = datetime.now(tz=timezone.utc).isoformat()
    for doc in docs:
        doc.metadata["source_file"] = file_path.name
        doc.metadata["ingestion_date"] = ingestion_date

    return docs


def load_directory(directory: Path) -> list[Document]:
    """
    Walk an entire directory and load all supported files.

    Args:
        directory: Path to the directory containing knowledge base files.

    Returns:
        Combined list of Document objects from all supported files.
    """
    directory = Path(directory)
    all_docs: list[Document] = []
    supported = {".txt", ".html"}

    for file_path in sorted(directory.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in supported:
            try:
                docs = load_documents(file_path)
                all_docs.extend(docs)
                logger.info("Loaded %d doc(s) from %s", len(docs), file_path.name)
            except Exception as exc:
                logger.warning("Skipping %s: %s", file_path.name, exc)

    logger.info("Total documents loaded: %d", len(all_docs))
    return all_docs


# ─────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────

def _load_by_extension(file_path: Path, extension: str) -> list[Document]:
    """Dispatch to the right loader based on file extension."""
    if extension == ".txt":
        return _load_text(file_path)
    elif extension == ".html":
        return _load_html(file_path)
    else:
        raise ValueError(
            f"Unsupported file type: '{extension}'. "
            "Supported types are: .txt, .html"
        )


def _load_text(file_path: Path) -> list[Document]:
    """
    Load a plain text file.

    📚 Note: We return a list with ONE document per file. The file's full
    content becomes a single Document at this stage. The splitter.py module
    will later break it into smaller, overlapping chunks.
    """
    content = file_path.read_text(encoding="utf-8")
    return [Document(page_content=content, metadata={"source_type": "text"})]


def _load_html(file_path: Path) -> list[Document]:
    """
    Load an HTML file, strip all tags, and return clean text.

    📚 Note: BeautifulSoup is the industry-standard HTML parser. We use
    `get_text(separator=" ", strip=True)` to merge all visible text nodes
    into a single clean string, removing navigation menus, scripts, and
    style blocks automatically.

    This is how you'd handle a Confluence page export or a help centre
    article downloaded as HTML.
    """
    raw_html = file_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "html.parser")

    # Extract metadata from <meta> tags if present (e.g. author, date from Confluence)
    author = _extract_meta(soup, "author")
    created_date = _extract_meta(soup, "date")
    page_title = soup.title.string.strip() if soup.title else ""

    clean_text = soup.get_text(separator=" ", strip=True)

    metadata: dict = {"source_type": "html"}
    if author:
        metadata["author"] = author
    if created_date:
        metadata["created_date"] = created_date
    if page_title:
        metadata["title"] = page_title

    return [Document(page_content=clean_text, metadata=metadata)]


def _extract_meta(soup: BeautifulSoup, name: str) -> str:
    """Extract a <meta name='...'> tag value from an HTML document."""
    tag = soup.find("meta", attrs={"name": name})
    if tag and tag.get("content"):
        return str(tag["content"])
    return ""
