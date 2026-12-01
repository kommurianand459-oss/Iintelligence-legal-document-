# ⚖️ Intelligent Legal Document Answering (with DevOps Integration)

> **Enterprise-Grade AI/ML Legal Question-Answering System powered by RAG (Retrieval-Augmented Generation) and integrated with complete DevOps & DevSecOps practices: Git, Docker, Docker Compose, GitHub Actions CI/CD, Automated PyTest Suite, Observability/Logging, and Cloud Deployment.**

---

## 📌 1. Project Overview & Objective

This project is an AI-powered legal document question-answering system tailored as a **BTech Capstone / AI Project with DevOps Integration**. 

### Core Capabilities:
1. **Multi-Page Legal PDF Parsing**: Extracts text page-by-page using `pypdf` with scan detection.
2. **Page-Preserving Chunking**: 1,000-character sliding window with 200-character overlap that strictly tags every chunk with its exact source page.
3. **Dense Vector Embeddings**: `sentence-transformers` using `all-MiniLM-L6-v2` (384-dimensional dense representations).
4. **Local Vector Database**: `ChromaDB` for cosine similarity nearest-neighbor retrieval.
5. **Grounded LLM Generation**: Uses the `requests` library to query high-speed OpenAI-compatible APIs (Groq or OpenAI) with strict factual guardrails against legal hallucination.
6. **Exact Page Citations & Sources**: Interactive Streamlit UI displaying exact page numbers, chunk IDs, and similarity distances.

---

## 🚀 2. DevOps & DevSecOps Architecture

```text
               DEVELOPER WORKSPACE (VS Code)
                            │
                            ▼
              [ Git Local Version Control ]
              (Branching, Commit Hygiene, .gitignore)
                            │
                            ▼ git push origin main
                  GITHUB REPOSITORY
                            │
                            ▼ (Webhook Trigger)
         GITHUB ACTIONS CI/CD PIPELINE (.github/workflows/ci-cd.yml)
      ┌─────────────────────────────────────────────────────────────┐
      │  STAGE 1: Lint & Code Standards (flake8, syntax check)       │
      │  STAGE 2: Automated Tests & Coverage (pytest, pytest-cov)    │
      │  STAGE 3: Docker Build & Image Validation (Docker Buildx)   │
      │  STAGE 4: Automated Cloud Deployment (Render / Docker Hub)  │
      └─────────────────────────────────────────────────────────────┘
                            │
                            ▼ (Auto-Deployment)
          PRODUCTION CLOUD PLATFORM / DOCKER COMPOSE
  ┌─────────────────────────────────────────────────────────────────┐
  │  Docker Container (python:3.11-slim, Non-Root appuser:10001)    │
  │  ├── Streamlit Web UI (Port 8501)                               │
  │  ├── Persistent ChromaDB Volume (/app/chroma_db)               │
  │  ├── Rotating File Logger & Metrics Tracker (/app/logs)        │
  │  └── Healthcheck Monitor (/_stcore/health)                      │
  └─────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ 3. DevOps Components Implemented

| # | DevOps Component | File / Asset | Description |
|---|---|---|---|
| 1 | **Version Control** | `Git`, `.gitignore` | Structured commits, secret exclusion, clean repository hygiene. |
| 2 | **CI/CD Pipeline** | `.github/workflows/ci-cd.yml`, `Jenkinsfile` | 4-stage automated pipeline: Linting, Unit Testing, Docker build, and Cloud deploy. |
| 3 | **Containerization** | `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Multi-stage slim Docker image with non-root security user and persistent volumes. |
| 4 | **Automated Testing** | `tests/` directory (`pytest`) | Unit tests for PDF parsing, chunking, ChromaDB retrieval, mock LLM, and monitoring. |
| 5 | **Continuous Deployment** | `.github/workflows/ci-cd.yml`, `render.yaml` | Automatic build and deployment whenever code is pushed to `main`. |
| 6 | **Cloud Deployment** | `render.yaml`, Streamlit Cloud | Ready-to-deploy configuration for Render, Streamlit Community Cloud, or Google Cloud Run. |
| 7 | **Monitoring & Logging** | `monitoring.py`, `logs/app.log` | Rotating file logs, latency timers, query counters, and UI observability tab. |
| 8 | **Secure Configuration** | `config.py`, `.env.example` | Centralized config manager, safe defaults, and API key masking (DevSecOps). |
| 9 | **Complete Documentation** | `README.md` | Comprehensive guide for installation, execution, Docker, and Viva Q&A. |

---

## 📁 4. Project File Structure

```text
Intelligent-Legal-Document-Answering/
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml             # GitHub Actions automated CI/CD pipeline
│
├── tests/                        # Automated PyTest test suite
│   ├── __init__.py
│   ├── conftest.py               # Shared test fixtures & mocks
│   ├── test_pdf_processing.py    # Unit tests for PDF extraction & cleaning
│   ├── test_chunking.py          # Unit tests for page-preserving chunking
│   ├── test_embeddings_chroma.py # Integration tests for ChromaDB storage & search
│   ├── test_llm_api.py           # Unit tests for requests-based LLM generation
│   └── test_monitoring.py        # Unit tests for logging & latency metrics
│
├── documents/                    # Legal documents storage
│   └── Sample_Service_and_NDA_Agreement.pdf  # 3-page test agreement
│
├── chroma_db/                    # Persistent vector database storage
├── logs/                         # Rotating application log files (app.log)
│
├── app.py                        # Streamlit web application with UI & RAG pipeline
├── main.py                       # Standalone Terminal / CLI execution runner
├── config.py                     # Centralized configuration & secret masking
├── monitoring.py                 # Structured logging, metrics tracker, and healthcheck
├── create_sample_contract.py     # Script to generate sample multi-page legal PDFs
│
├── requirements.txt              # Core application dependencies
├── requirements-dev.txt          # Testing & linting dependencies (pytest, flake8)
├── .env.example                  # Environment configuration template
├── .env                          # Local secrets (never committed to Git)
├── .gitignore                    # Git exclusion rules
│
├── Dockerfile                    # Production Docker container definition
├── docker-compose.yml            # Docker Compose service orchestration
├── .dockerignore                 # Docker build exclusion rules
├── render.yaml                   # Render.com Infrastructure-as-Code manifest
├── Jenkinsfile                   # Alternative Jenkins CI/CD pipeline
│
├── run.bat                       # 1-Click launcher for Streamlit Web UI (CMD)
├── run.ps1                       # 1-Click launcher for Streamlit Web UI (PowerShell)
└── run_cli.bat                   # 1-Click launcher for Terminal CLI execution
```

---

## ⚙️ 5. Environment & Configuration Setup

1. Copy `.env.example` to create your local `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and set your API key:
   ```ini
   # Free instant Groq API key: https://console.groq.com/keys
   LLM_API_KEY=your_actual_api_key_here
   LLM_API_URL=https://api.groq.com/openai/v1/chat/completions
   LLM_MODEL=llama-3.1-8b-instant
   ```
   *(Note: The system also works in semantic retrieval mode even without an API key).*

---

## 💻 6. How to Run Locally

### Option A: Streamlit Web Interface (Recommended)
1. **Activate virtual environment**:
   * Windows: `.\venv\Scripts\Activate.ps1`
   * Linux/macOS: `source venv/bin/activate`
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the application**:
   ```bash
   python -m streamlit run app.py
   ```
4. Access in your browser at: `http://localhost:8501`

### Option B: Direct Terminal / CLI Mode (No Browser Needed)
To run questions directly in your terminal:
```bash
python main.py
```
Or double-click `run_cli.bat`.

---

## 🐳 7. Docker & Docker Compose Setup

### Option A: Using Docker Compose (Simplest)
To build and launch the application with persistent volumes and healthchecks in one command:
```bash
docker-compose up --build
```
* **Web UI**: Access at `http://localhost:8501`
* **Stop containers**: `docker-compose down`

### Option B: Using Standalone Docker Commands
1. **Build Docker Image**:
   ```bash
   docker build -t intelligent-legal-qa:latest .
   ```
2. **Run Container**:
   ```bash
   docker run -d \
     --name legal_qa_app \
     -p 8501:8501 \
     --env-file .env \
     -v legal_chroma_data:/app/chroma_db \
     -v legal_logs:/app/logs \
     intelligent-legal-qa:latest
   ```
3. **Check Container Status & Logs**:
   ```bash
   docker ps
   docker logs -f legal_qa_app
   ```

---

## 🧪 8. Automated Testing & Code Quality

Run the automated test suite with coverage reporting:
```bash
# Install development and testing dependencies
pip install -r requirements-dev.txt

# Execute all unit and integration tests
pytest tests/ -v

# Run with test coverage report
pytest tests/ -v --cov=. --cov-report=term-missing
```

### Tests Covered:
* `test_pdf_processing.py`: Validates text extraction, whitespace cleaning, 0-byte detection, and corrupted file handling.
* `test_chunking.py`: Validates 1,000-character chunk sizes, 200-character overlaps, and 1-indexed page preservation.
* `test_embeddings_chroma.py`: Validates vector embedding creation, ChromaDB indexing, and cosine similarity retrieval.
* `test_llm_api.py`: Validates requests-based HTTP API calls, prompt formatting, 401 Unauthorized handling, and timeouts.
* `test_monitoring.py`: Validates rotating file logging, latency timers, and health report generation.

---

## 🔄 9. CI/CD Pipeline (GitHub Actions & Jenkins)

### GitHub Actions Pipeline
The pipeline file is located at [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml). It automatically triggers on every `push` and `pull_request` to `main`:

1. **Lint Stage**: Executes `flake8` and syntax verification.
2. **Test Stage**: Spins up Python 3.11, installs `requirements-dev.txt`, runs `pytest`, and uploads coverage reports.
3. **Docker Build Stage**: Uses Docker Buildx to build the container image and caches layers for fast builds.
4. **Deploy Stage**: Triggers automatic cloud deployment when changes are pushed to `main`.

### Setting GitHub Secrets for Continuous Deployment:
Navigate to your GitHub Repository -> **Settings** -> **Secrets and variables** -> **Actions**, and add:
* `LLM_API_KEY`: Your production Groq or OpenAI key.
* `RENDER_DEPLOY_HOOK_URL`: *(Optional)* Webhook URL from Render.com for instant redeploys.
* `DOCKER_USERNAME` & `DOCKER_PASSWORD`: *(Optional)* If publishing image to Docker Hub.

---

## ☁️ 10. Cloud Deployment Guide

### Option 1: Streamlit Community Cloud (Free & 1-Click)
1. Push your repository to GitHub.
2. Visit [share.streamlit.io](https://share.streamlit.io) and log in with GitHub.
3. Click **"New App"**, select your repository, branch (`main`), and set Main file path to `app.py`.
4. Under **Advanced Settings**, paste your `.env` contents into **Secrets**.
5. Click **Deploy**. Your app is now live with a public URL!

### Option 2: Render.com (Docker Web Service via `render.yaml`)
1. Create a free account at [render.com](https://render.com).
2. Click **New +** -> **Blueprint**.
3. Connect your GitHub repository. Render will automatically detect [`render.yaml`](render.yaml).
4. Enter your `LLM_API_KEY` in the environment secrets.
5. Click **Apply**. Render will automatically build the `Dockerfile` and provision persistent disk storage for ChromaDB!

### Option 3: Google Cloud Run (Serverless Container)
```bash
# Build & submit image to Google Artifact Registry
gcloud builds submit --tag gcr.io/<PROJECT_ID>/intelligent-legal-qa:latest

# Deploy to Cloud Run
gcloud run deploy intelligent-legal-qa \
  --image gcr.io/<PROJECT_ID>/intelligent-legal-qa:latest \
  --platform managed \
  --port 8501 \
  --allow-unauthenticated \
  --set-env-vars LLM_API_KEY=your_key,ENVIRONMENT=production
```

---

## 📊 11. Monitoring, Error Logging & DevSecOps

* **Rotating File Logging**: All application events, extraction warnings, and errors are logged to [`logs/app.log`](logs/app.log) (max 5MB per file, rotating 3 backups).
* **Latency Instrumentation**: The system measures and logs execution time for:
  * PDF Text Extraction (`avg_pdf_extraction_sec`)
  * Vector Similarity Search (`avg_vector_search_sec`)
  * LLM API Inference (`avg_llm_inference_sec`)
* **Real-time Observability UI**: Expand the **"📊 DevOps Observability & Health"** section in the Streamlit sidebar to inspect live uptime, query counters, and the latest application logs.
* **Secret Protection**: API keys are dynamically masked (e.g. `gsk_...9a12`) in logs and UI displays to prevent accidental credential leakage during demonstrations.

---

## 🎓 12. BTech Viva / Examiner Q&A Guide

**Q1: Why integrate DevOps and Docker into a Machine Learning / AI project?**  
*Answer:* AI applications often suffer from the *"it works on my machine"* syndrome due to heavy dependencies (PyTorch, transformers, OS-specific C++ extensions). Docker encapsulates Python, CUDA/CPU libraries, and the exact dependencies into an immutable container image. DevOps (CI/CD) ensures that any code changes are automatically tested and validated before reaching users.

**Q2: How does the CI/CD pipeline prevent application failure in production?**  
*Answer:* The pipeline automatically runs automated tests (`pytest`) against every pull request or push. If a developer accidentally breaks the chunking logic or introduces a syntax error, the build fails at the `test` stage and deployment is blocked, preventing broken code from reaching production.

**Q3: What DevSecOps practices are implemented in this repository?**  
*Answer:*  
1. Secrets separation via `.env` and `.env.example`, protected by `.gitignore` and `.dockerignore`.
2. Dynamic API key masking (`config.get_masked_api_key`) to avoid plain-text credential leaks in logs or UI.
3. Running the container under an unprivileged user (`appuser:10001`) rather than `root` to prevent privilege escalation.
4. Container healthcheck monitoring at `/_stcore/health`.

**Q4: How is vector data persisted when running inside Docker?**  
*Answer:* Containers are ephemeral by default. We configure Docker named volumes (`chroma_data:/app/chroma_db`) in `docker-compose.yml`. Even if the container is stopped, updated, or rebuilt, the indexed legal document vectors and embeddings persist on the host system without loss.
