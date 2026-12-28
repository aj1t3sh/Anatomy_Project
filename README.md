# Anatomy – AI Viva Examiner

> **Anatomy Viva Examiner That Grades Spoken Answers and Checks Labelled Diagrams Against Textbook Knowledge.**

A modular, microservice-based full-stack AI academic platform implementing **Module 1 (Google Gemini Multimodal AI)**, **Module 2 (Three From-Scratch PyTorch Transformers)**, and **Module 3 (Anatomy RAG with ChromaDB)** behind a shared **JWT + Argon2id RBAC** security layer and **Docker Compose** deployment.

> **Scope Notice:** This phase implements **Modules 1, 2, and 3 only**. Module 4 fine-tuning is intentionally excluded from this phase.

---

## 1. Architecture Overview

```mermaid
flowchart TB
    User["Browser (Student / Professor / Admin)"] --> Frontend["React + Vite + Tailwind + Nginx (:3000)"]
    Frontend -->|/api/*| Gateway["API Gateway - FastAPI (:8000)"]

    subgraph Internal Network ["Private Docker Network (anatomy_internal)"]
        Gateway --> Auth["Auth & Dashboard Service (:8001)"]
        Gateway --> M1["Module 1: Multimodal Gemini (:8002)"]
        Gateway --> M2["Module 2: Custom Transformers (:8003)"]
        Gateway --> M3["Module 3: Anatomy RAG (:8004)"]

        Auth --> Mongo[("MongoDB 7.0\n(Persistent Volume)")]
        M1 --> Mongo
        M3 --> Mongo
        M3 --> Chroma[("ChromaDB\n(Persistent Volume)")]
    end

    M1 --> Gemini["Google Gemini API"]
    M3 --> Gemini
    M3 --> ST["Sentence-Transformers\nall-MiniLM-L6-v2"]
```

Only the **Frontend (`:3000`)** and **API Gateway (`:8000`)** are exposed publicly. **MongoDB**, **ChromaDB**, and all module microservices communicate strictly inside the private Docker bridge network.

---

## 2. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React 18, Vite, Tailwind CSS, Axios, React Router, Recharts, Lucide React |
| **Backend** | Python 3.11+, FastAPI, Pydantic v2, Uvicorn, HTTPX |
| **Module 1 AI** | Google Gemini API (`google-genai` SDK) for Text, Audio, Video, Image |
| **Module 2 AI** | PyTorch (from-scratch Encoder-Only, Decoder-Only, Encoder-Decoder), scikit-learn |
| **Module 3 AI** | Sentence-Transformers (`all-MiniLM-L6-v2`), ChromaDB, pypdf, BeautifulSoup4, Gemini |
| **Database** | MongoDB (application data), ChromaDB (persistent vector embeddings) |
| **Security** | Argon2id password hashing, JWT Access + Refresh rotation, RBAC (Student / Professor / Admin) |
| **Deployment** | Docker, Docker Compose, Nginx reverse proxy |
| **Testing** | pytest (with mocked Gemini calls & isolated `mongomock` database) |

---

## 3. Repository Structure

```text
Anatomy_Project/
├── api_gateway/            # FastAPI reverse proxy & aggregated /health
├── auth_service/           # JWT auth, RBAC, admin user mgmt, dashboards, viva history
├── module_1_multimodal/    # Independent text, audio, video, image Gemini services
├── module_2_transformers/  # Custom tokenizer, dataset builder, 3 PyTorch models, checkpoints
├── module_3_rag/           # Multi-format loaders, chunker, embedder, ChromaDB, eval (24 Qs)
├── shared/                 # Shared config, MongoDB, JWT auth, RBAC dependencies, logging
├── frontend/               # 18-view medical education dashboard (Navy/Teal/White)
├── datasets/               # Raw/processed datasets, RAG corpus, dataset provenance README
├── tests/                  # Auth, Module 1, Module 2, Module 3, and integration pytest suites
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

---

## 4. Module-Wise Implementation & Real Results

### Module 1: Existing AI with Multimodal Data (Google Gemini)
Reads `GEMINI_API_KEY` from environment variables (never hardcoded). Uses four independent services with strict Pydantic JSON validation and MongoDB persistence:
- **`POST /module1/text`**: Returns `{explanation, functions, relations, clinical_note}`.
- **`POST /module1/audio`**: Accepts spoken viva recordings/uploads (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.webm`, `.flac`, `.aac`); returns `{transcript, accuracy_score, missing_points, terminology_errors}`.
- **`POST /module1/video`**: Analyzes lecture/dissection clips; validates `MM:SS` / `HH:MM:SS` timestamps and returns `{summary, mcqs}`.
- **`POST /module1/image`**: Grades labelled diagrams; separates visible errors, missing labels, and unreadable handwriting; returns `{labels, overall_score, missing_labels, unreadable_labels}`.

### Module 2: Build Your Own Transformers (PyTorch from Scratch)
No pretrained weights are used. See [`datasets/README.md`](datasets/README.md) for dataset provenance, licensing (CC BY 4.0 locally curated 60-structure anatomy corpus), preprocessing, and zero-leakage splits.

| Architecture | Task | Params | Vocab | Device | Duration | Real Held-Out Test Metrics |
| --- | --- | ---: | ---: | --- | ---: | --- |
| **Encoder-Only** (`AnatomyEncoderClassifier`) | Body system (6 classes) + Difficulty (3 classes) | 200,457 | 519 | CPU | 3.91s | **System Acc: 100.0%**, F1: 1.000 · **Difficulty Acc: 85.19%**, F1: 0.8561 |
| **Decoder-Only** (`AnatomyDecoderLM`) | Clinical follow-up question generation | 508,672 | 803 | CPU | 8.86s | Test Loss: **3.4307**, PPL: **30.897**, Token F1: **0.0565** |
| **Encoder-Decoder** (`AnatomySeq2SeqTransformer`) | Passage → concise revision note | 818,944 | 1,218 | CPU | 12.42s | Test Loss: **1.9684**, PPL: **7.159**, ROUGE-L: **0.3531**, Token F1: **0.3877** |

Decoder sampling comparisons across `temperature`, `top_k`, and `top_p` are saved inside `module_2_transformers/checkpoints/comparison_report.json` and rendered interactively in the frontend Metrics & Training dashboard.

**Honest Limitation:** Because the curated corpus contains 60 anatomical structures (252 / 168 / 126 train samples), the Encoder classifies in-domain structures strongly, while the Decoder and Seq2Seq models show realistic small-corpus errors (cross-structure blending on unseen passages). See `datasets/README.md` for scaling up with OpenStax / MedMCQA.

### Module 3: Anatomy Retrieval-Augmented Generation (RAG)
- **Multi-format ingestion:** PDF textbook sections (`pypdf`), plain text, Markdown practical manuals, HTML web pages (`BeautifulSoup4`), JSON records, CSV anatomy glossary tables, and lecture transcripts.
- **Chunking justification:** Defaults to `chunk_size=600` characters with `chunk_overlap=100` characters — large enough to retain an organ's function + anatomical relations + clinical note in one semantic unit, with overlap preventing boundary truncation.
- **Vector Store:** Persistent **ChromaDB** (`hnsw:space=cosine`) with `sentence-transformers/all-MiniLM-L6-v2` embeddings (95 chunks indexed across 7 documents).
- **Deterministic Confidence:** Calculated directly from retrieval evidence (`0.70 * top_sim + 0.20 * mean_top3_sim + 0.10 * query_term_coverage`), never from an arbitrary LLM number.
- **Mandatory Refusal:** Queries below `RAG_SIMILARITY_THRESHOLD` (default `0.35`) or flagged as insufficient evidence refuse with zero fabricated citations.

**Executed 24-Question Evaluation (`module_3_rag/evaluation/evaluation_report.json`):**
(18 in-scope anatomy questions across 6 organ systems + 6 out-of-scope refusal tests)

| Metric | Score |
| --- | ---: |
| Retrieval Hit Rate | **100.0%** |
| Retrieval Precision@5 | **60.0%** |
| Answer Faithfulness (expected term coverage) | **95.83%** |
| Source Relevance (mean top-1 cosine similarity) | **0.6732** |
| Correct Refusal Rate (unsupported queries) | **100.0%** |

---

## 5. Authentication, JWT & RBAC

- **Password Hashing:** Argon2id (`argon2-cffi`).
- **Tokens:** Short-lived JWT Access Token (30 min) + rotating Refresh Token (7 days) persisted in MongoDB `refresh_tokens` with revocation on logout/refresh.
- **Roles:**
  - `student`: Access only their own viva sessions, diagrams, scores, and RAG/transformer tools.
  - `professor`: Review cohort student performance, viva history, missing concepts, and manage knowledge base ingestion.
  - `admin`: Manage users/roles, delete accounts, view system health/logs, and manage knowledge base ingestion.
- **HTTP Codes:** `401 Unauthorized` for missing/invalid/expired tokens; `403 Forbidden` for insufficient roles or attempts to read another student's history.

---

## 6. MongoDB Collections

`users`, `refresh_tokens` (TTL indexed on `expires_at`), `viva_sessions`, `viva_answers`, `diagram_submissions`, `video_analyses`, `student_performance`, `knowledge_documents`, `system_logs`.

---

## 7. Quick Start

### Environment Configuration

```bash
cp .env.example .env
# Edit .env and set a strong JWT_SECRET_KEY and your real GEMINI_API_KEY
```

### Option A: Docker Compose (Recommended)

```bash
docker compose up -d --build
```

- **Frontend:** http://localhost:3000
- **API Gateway & Swagger Docs:** http://localhost:8000/docs
- **Aggregated Health:** http://localhost:8000/health

### Option B: Local Development

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Start MongoDB locally (or set MONGO_URI in .env)
mongod --dbpath ./mongo_data

# 2. Optional: Rebuild & retrain Module 2 custom transformers
python -m module_2_transformers.training.train_all

# 3. Seed & evaluate Module 3 RAG corpus in local ChromaDB
python -m module_3_rag.ingestion.build_rag_corpus

# 4. Run microservices (separate terminals)
uvicorn auth_service.main:app --port 8001 --reload
uvicorn module_1_multimodal.main:app --port 8002 --reload
uvicorn module_2_transformers.main:app --port 8003 --reload
uvicorn module_3_rag.main:app --port 8004 --reload
uvicorn api_gateway.main:app --port 8000 --reload

# 5. Start React Frontend
cd frontend && npm install && npm run dev
```

---

## 8. Automated Testing & Manual Gemini Testing

Run the full automated test suite (no paid Gemini API calls needed):

```bash
.venv/bin/pytest tests/ -v
```

**Manual Live Gemini Testing:**
1. Set a valid `GEMINI_API_KEY` in `.env` and restart `module_1_multimodal` and `module_3_rag`.
2. Sign in at `http://localhost:3000` (or via `POST /auth/login`).
3. Test `POST /module1/text`, upload/record audio at `/module1/audio`, upload a short clip at `/module1/video`, upload a labelled diagram at `/module1/image`, and ask grounded questions at `/module3`.

---

## 9. REST API Reference

| Group | Endpoints |
| --- | --- |
| **Auth** | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, `PUT /auth/me` |
| **Admin / Common** | `GET /admin/users`, `PATCH /admin/users/{id}/role`, `DELETE /admin/users/{id}`, `GET /dashboard/stats`, `GET /viva/history`, `GET /health` |
| **Module 1** | `POST /module1/text`, `POST /module1/audio`, `POST /module1/video`, `POST /module1/image` |
| **Module 2** | `POST /module2/encoder/predict`, `POST /module2/decoder/generate`, `POST /module2/encoder-decoder/summarize`, `GET /module2/models`, `GET /module2/training/history`, `GET /module2/evaluation` |
| **Module 3** | `POST /module3/ingest`, `POST /module3/query`, `GET /module3/documents`, `DELETE /module3/documents/{id}`, `POST /module3/evaluate`, `GET /module3/evaluation/latest` |

---

## 10. GitHub Repository

- **Repository:** https://github.com/aj1t3sh/Anatomy_Project
- **Primary Branch:** `main`
- **Commit Milestones:** Auth & architecture → Module 1 → Module 2 → Module 3 → Frontend & Docker deployment.

---

## 11. Screenshots

Add captured screenshots of the Student/Professor/Admin dashboards, Audio Viva Grader, Diagram Evaluator, Transformer Lab charts, and RAG Citations interface under `docs/screenshots/` after launching the stack locally.

---

## 12. Limitations & Future Improvements

- **Live Gemini Endpoints:** Require the user's own `GEMINI_API_KEY`; without it, Module 1 and Module 3 synthesis cleanly return structured `503` errors while retrieval, refusal, auth, and Module 2 operate fully offline.
- **Module 2 Corpus Scale:** Expanding from 60 curated structures to OpenStax Anatomy & Physiology 2e / MedMCQA anatomy pairs will substantially improve Decoder and Seq2Seq generalization.
- **Future Phase (Module 4):** LoRA / QLoRA domain fine-tuning is planned for the next project phase.
