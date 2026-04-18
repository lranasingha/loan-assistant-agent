"""
Tests for the /chat REST endpoint.

📚 Coaching Note — What are we testing here?
─────────────────────────────────────────────────────────────────────
We test our OWN code (FastAPI routing, request validation, response shape)
but we DO NOT test the LLM itself. Testing real LLMs in automated tests is:
  - Slow (seconds per response)
  - Non-deterministic (the same prompt can return different answers)
  - Requires Ollama to be running (breaks CI/CD pipelines)

The solution is MOCKING: we replace the real RAG chain with a fake one that
instantly returns a predictable answer. Our tests then verify that:
  1. Our endpoint correctly calls the chain
  2. Our endpoint returns the response in the expected JSON shape
  3. Our endpoint validates the request properly (e.g. rejects empty questions)
  4. Our endpoint handles errors from the chain gracefully

This is a fundamental testing pattern called "unit testing with test doubles".
─────────────────────────────────────────────────────────────────────
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


# ─────────────────────────────────────────────────────────
# Tests: /chat endpoint
# ─────────────────────────────────────────────────────────

class TestChatEndpoint:
    """Tests for POST /chat."""

    @patch("app.main.get_rag_chain")
    def test_chat_returns_answer(self, mock_get_chain: MagicMock):
        """A valid question must return a JSON body with 'answer' and 'sources'."""
        # Arrange: set up the fake RAG chain
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {
            "answer": "You need 2 years of accounts and 6 months of bank statements.",
            "context": [],
        }
        mock_get_chain.return_value = mock_chain

        # Import here so the patch is already in place
        from app.main import app
        client = TestClient(app)

        # Act
        response = client.post("/chat", json={"question": "What documents do I need?"})

        # Assert
        assert response.status_code == 200
        body = response.json()
        assert "answer" in body
        assert "sources" in body
        assert "documents" in body["answer"].lower() or len(body["answer"]) > 0

    @patch("app.main.get_rag_chain")
    def test_chat_returns_sources(self, mock_get_chain: MagicMock):
        """The response must include source metadata so users can verify answers."""
        from langchain_core.documents import Document

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {
            "answer": "The interest rate starts from 6.9% APR.",
            "context": [
                Document(
                    page_content="Rate: 6.9% APR",
                    metadata={"source_file": "loan_products.txt", "source_type": "text", "chunk_index": 0},
                )
            ],
        }
        mock_get_chain.return_value = mock_chain

        from app.main import app
        client = TestClient(app)

        response = client.post("/chat", json={"question": "What is the interest rate?"})
        body = response.json()

        assert response.status_code == 200
        assert isinstance(body["sources"], list)
        assert body["sources"][0]["source_file"] == "loan_products.txt"

    def test_chat_rejects_empty_question(self):
        """An empty question string must return HTTP 422 Unprocessable Entity."""
        from app.main import app
        client = TestClient(app)

        response = client.post("/chat", json={"question": ""})
        assert response.status_code == 422

    def test_chat_rejects_missing_question_field(self):
        """A request body with no 'question' field must return HTTP 422."""
        from app.main import app
        client = TestClient(app)

        response = client.post("/chat", json={"text": "hello"})
        assert response.status_code == 422

    @patch("app.main.get_rag_chain")
    def test_chat_handles_chain_error_gracefully(self, mock_get_chain: MagicMock):
        """If the LLM chain throws, the endpoint must return HTTP 503, not crash."""
        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = RuntimeError("Ollama is not running")
        mock_get_chain.return_value = mock_chain

        from app.main import app
        client = TestClient(app)

        response = client.post("/chat", json={"question": "What loans do you offer?"})
        assert response.status_code == 503
        assert "unavailable" in response.json()["detail"].lower()
