# Business Loan Assistant AI Agent 🏦

A simple AI chat assistant powered by a RAG (Retrieval-Augmented Generation) serving credit applicants. It runs on a local vector database (Chroma) and a local LLM via Ollama. 

It is built with future-proofed architectural boundaries enabling a smooth transition to AWS Bedrock. 

The main purpose of this project is to demonstrate and test LLM based agentic AI pipeline powered by custom data sources via a RAG. It is a work in progress and is not intended for production use.

## 🛠 Tech Stack
- **API Backend:** FastAPI (`app/main.py`)
- **Frontend shell:** Streamlit (`frontend/app.py`)
- **Dependency Management:** `uv` (`pyproject.toml`)
- **Agent Orchestration:** Langchain Expressions Language (LCEL)
- **Local Models:** Ollama (`llama3.1:8b` for generation, `nomic-embed-text` for embeddings)
- **Vector DB:** ChromaDB (Local filesystem persistence)
- **Quality Assurance:** Strictly TDD using `pytest`

---

## 🚦 Quick Start (Local Development)

### 1. Prerequisites 
- Ensure Python (>=3.11) is installed.
- Ensure `uv` is installed globally (`pip install uv`).
- Install [Ollama](https://ollama.com) and pull models locally:
  ```bash
  ollama pull llama3.1:8b
  ollama pull nomic-embed-text
  ```

### 2. Setup & Install Dependencies
Clone the repository and install all dependencies (this automatically builds the `.venv`):
```bash
uv sync --all-extras --dev
```

### 3. Configure the Environment
Copy the example environment securely (already `.gitignore`'d):
```bash
cp .env.example .env
```
*(By default, this is configured for local `ollama` usage).*

### 4. Vectorize the Knowledge Base
Ingest the raw knowledge base documents (`/agent_data`) into the Chroma vector database:
```bash
.venv/bin/python -m app.ingestion.ingest
```

### 5. Start the Services
Run the backend and frontend in separate terminals.

**Terminal 1 (FastAPI Backend):**
```bash
.venv/bin/uvicorn app.main:app --reload --log-level info
```

**Terminal 2 (Streamlit UI):**
```bash
.venv/bin/streamlit run frontend/app.py
```
*(The UI runs at `http://localhost:8501` and connects to the backend on `http://localhost:8000`)*

---

## 🧪 Testing

The codebase was written strictly via TDD (Red-Green-Refactor).
All external API connections (to Ollama/Chroma) are efficiently mocked using `unittest.mock`. 

To run the test suite:
```bash
.venv/bin/pytest -v
```

---

## 🚀 Switching to Production (AWS Bedrock)

The application has been explicitly decoupled using **The Factory Pattern** so that the underlying models can be swapped out without altering our business or RAG logic.

To flip the application onto enterprise-grade foundation models:

1. Install the AWS integration packages:
   ```bash
   uv add langchain-aws boto3
   ```
2. Update your `.env` configuration:
   ```ini
   # Switch from 'ollama' to 'bedrock'
   MODEL_PROVIDER=bedrock

   # Set standard AWS credentials
   AWS_ACCESS_KEY_ID=your_access_key
   AWS_SECRET_ACCESS_KEY=your_secret_key
   AWS_REGION=us-east-1

   # Specify Claude & Titan embedding models
   BEDROCK_MODEL=anthropic.claude-3-5-sonnet-20241001-v1:0
   BEDROCK_EMBEDDING_MODEL=amazon.titan-embed-text-v2:0
   ```
3. Re-run `app.ingestion.ingest` (Because Titan vectors are embedded differently than Nomic vectors, the Chroma database needs a fresh ingestion) and start the server!

## 🔐 Security & Compliance Note
- **API Keys / Tokens**: Are managed STRICTLY via `.env`. `.gitignore` ensures the `.env` file never reaches the default branch.
- **Data Governance**: In default setup, the vector data and LLM remain mathematically segregated inside local RAM/SSD via Ollama. No data is sent to external services.

