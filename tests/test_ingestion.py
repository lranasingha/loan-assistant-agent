"""
Unit tests for the document ingestion pipeline.

We test the ingestion logic WITHOUT touching Ollama or Chroma.
This is important: tests that hit real AI models are slow, brittle,
and need network access. We test our OWN code in isolation here.
"""
import pytest
from pathlib import Path
from app.ingestion.loader import load_documents
from app.ingestion.splitter import split_documents


# ─────────────────────────────────────────────────────────
# Fixtures: temporary test data files
# ─────────────────────────────────────────────────────────

@pytest.fixture()
def txt_file(tmp_path: Path) -> Path:
    """Creates a temporary plain-text file for testing."""
    f = tmp_path / "test_loan.txt"
    f.write_text(
        "Small Business Loan\nAmount: £10,000 to £250,000\nRate: 6.9% APR\n"
        "Eligibility: 2 years trading minimum. UK registered business required.\n"
        * 10  # repeat to ensure it's long enough to split
    )
    return f


@pytest.fixture()
def html_file(tmp_path: Path) -> Path:
    """Creates a temporary HTML file for testing."""
    f = tmp_path / "test_faq.html"
    f.write_text(
        "<html><body>"
        "<h1>FAQ</h1>"
        "<h2>What documents do I need?</h2>"
        "<p>You need your last 2 years of accounts and 6 months bank statements.</p>"
        "<h2>How long does approval take?</h2>"
        "<p>Decisions for loans under £50,000 take 24 to 48 hours.</p>"
        "</body></html>"
    )
    return f


# ─────────────────────────────────────────────────────────
# Tests: loader
# ─────────────────────────────────────────────────────────

class TestDocumentLoader:
    def test_loads_txt_file_with_correct_metadata(self, txt_file: Path):
        """Loader must attach source_type and source_file metadata to plain text docs."""
        docs = load_documents(txt_file)

        assert len(docs) > 0
        doc = docs[0]
        assert doc.metadata["source_type"] == "text"
        assert doc.metadata["source_file"] == txt_file.name
        assert "ingestion_date" in doc.metadata

    def test_loads_html_file_strips_html_tags(self, html_file: Path):
        """Loader must extract clean text from HTML — no raw <tags> in the content."""
        docs = load_documents(html_file)

        assert len(docs) > 0
        full_text = " ".join(d.page_content for d in docs)
        assert "<html>" not in full_text
        assert "<h2>" not in full_text
        assert "documents" in full_text.lower()

    def test_loads_html_file_with_correct_metadata(self, html_file: Path):
        """Loader must attach source_type='html' for HTML files."""
        docs = load_documents(html_file)

        doc = docs[0]
        assert doc.metadata["source_type"] == "html"
        assert doc.metadata["source_file"] == html_file.name

    def test_raises_for_unsupported_file_type(self, tmp_path: Path):
        """Loader must raise a clear ValueError for unsupported file extensions."""
        pdf_file = tmp_path / "test.pdf"
        pdf_file.write_bytes(b"%PDF-1.4 fake content")

        with pytest.raises(ValueError, match="Unsupported file type"):
            load_documents(pdf_file)


# ─────────────────────────────────────────────────────────
# Tests: splitter
# ─────────────────────────────────────────────────────────

class TestDocumentSplitter:
    def test_splits_long_document_into_multiple_chunks(self, txt_file: Path):
        """A long document must produce more than one chunk."""
        docs = load_documents(txt_file)
        chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)

        assert len(chunks) > 1

    def test_chunks_preserve_metadata(self, txt_file: Path):
        """Every chunk must carry the metadata from its parent document."""
        docs = load_documents(txt_file)
        chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)

        for chunk in chunks:
            assert "source_type" in chunk.metadata
            assert "source_file" in chunk.metadata
            assert "ingestion_date" in chunk.metadata

    def test_chunks_have_chunk_index_metadata(self, txt_file: Path):
        """Each chunk must have a 'chunk_index' so we can trace it back."""
        docs = load_documents(txt_file)
        chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)

        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i

    def test_chunk_content_is_not_empty(self, txt_file: Path):
        """No chunk should be empty or contain only whitespace."""
        docs = load_documents(txt_file)
        chunks = split_documents(docs, chunk_size=200, chunk_overlap=20)

        for chunk in chunks:
            assert chunk.page_content.strip() != ""
