from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    """
    Test standard HTTP 200 OK for our health check endpoint.
    This ensures the server is up and responsive before we attach any LLMs.
    """
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
