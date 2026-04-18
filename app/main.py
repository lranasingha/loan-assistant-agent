from fastapi import FastAPI

app = FastAPI(
    title="Business Loan Assistant API",
    description="Backend API for the Business Loan Assistant Agent",
    version="1.0.0",
)

@app.get("/health")
def health_check():
    """
    Basic health check endpoint.
    """
    return {"status": "ok"}
