# Advanced Agentic DSA RAG Pipeline & Quiz Generator

A full-stack, deeply-architected educational AI application built with React, FastAPI, Groq (Llama-3.1), FAISS, and Langchain AI. 

Unlike standard naïve RAG applications, this project implements a highly advanced **Self-Reflective Agentic Flow**. Before generating content, the AI actively analyzes its retrieved data, identifies missing educational gaps (like formal math proofs or Python architectures), and autonomously commands a Web Scraper Agent to fetch patching context directly from the live internet.

---

## 🧠 End-to-End Agentic AI (AAI) Architecture

The backbone of the application is a deeply enforced, multi-stage retrieval pipeline explicitly designed to **guarantee zero-hallucination**.

```mermaid
graph TD
    User([User Requests Topic]) --> |React Client| UI
    UI --> |POST /generate_notes| API[FastAPI Orchestrator]
    
    subgraph Phase 1: Hybrid Retrieval
    API --> |Query| FAISS[(FAISS Semantic Vector DB)]
    API --> |Query| BM25[(BM25 TF-IDF Keyword DB)]
    FAISS --> |Top 50 Semantically Similar| Merger{Combine & Deduplicate}
    BM25 --> |Top 50 Exact Keywords| Merger
    end

    subgraph Phase 2: Reranking
    Merger --> |~100 Documents| Reranker[ms-marco-MiniLM Cross-Encoder]
    Reranker --> |Sort by Exact Math Relevance| TopK[Top 4 Best Snippets]
    end

    subgraph Phase 3: Agentic Gap Analysis & Tool Calling
    TopK --> GapAnalyzer((Analyzer LLM - Temp 0.0))
    GapAnalyzer --> |Is something missing?| Logic{Knowledge Missing?}
    Logic -->|Yes| WebScraper([DDGS Web Scraper Agent])
    WebScraper --> |Live Web Context| Fortified[Fortified Local/Web Context]
    Logic -->|No| Fortified
    end

    subgraph Phase 4: Strictly-Grounded Execution
    Fortified --> MasterPrompt[Zero-Hallucination 17-Section Template]
    MasterPrompt --> GenLLM((Groq Llama-3.1 - Temp 0.3))
    GenLLM --> |Structured Markdown| API
    end
    
    API --> |Renders Dynamically| UI
```

### 1. Vector Database Initialization (`embed.py`)
- Slices raw source material meticulously using chunk-recursive strategy to maintain sentence and code borders.
- Embeds locally utilizing `HuggingFaceEmbeddings` into two separate index files for parallel searching.

### 2. Hybrid Retrieval Pipeline (`hybrid_retriever.py`)
- Typical Vector Searches fail at catching exact keyword queries (like `arr[i]`). 
- **The Fix:** Queries hit a BM25 Keyword-Matching array parallel to the FAISS Vector-Matching database, ensuring every potential angle is surfaced.

### 3. Cross-Encoder Reranking (`reranker_pipeline.py`)
- Standard embeddings compare proximity, but Cross-Encoders evaluate the *logical linkage* between query and text.
- The pipeline utilizes `cross-encoder/ms-marco-MiniLM-L-6-v2` to mathematically rank the 100 hybrid candidates and slice off only the top 3-5, actively avoiding the "lost in the middle" LLM context degradation.

### 4. Agentic Gap Evaluator (`llm.py:analyze_gaps` & `web_scraper_agent.py`)
- Generative AI is prone to filling missing context via hallucination.
- **The Agentic Protocol:** A dedicated low-temp LLM reads the final top 4 snippets. It asks: *"Does this local data contain everything needed to fulfill an expert 17-section textbook guide?"*
- If historical background or Python syntax is missing in the local database chunks, the Agent organically spawns `duckduckgo-search` queries, fetching exact live web snippets to append into the context matrix.

### 5. Zero-Hallucination Content Generation (`llm.py:generate_answer`)
- Groq's high-speed inference engine is locked down by a powerful instructional protocol. Everything it writes strictly requires source citations `[Source: X]`. 
- The outcome is a hyper-structured, textbook-style explanation spanning intuition, algorithms, edge-cases, common mistakes, and expert mental models.

---

## 🏗️ The Full-Stack Topography

### Backend (`/main.py`)
Powered by **FastAPI** to organically bridge the AI processing to the Web client.
- Globally boots up and warms the BM25 and FAISS indices in-memory instantly on Port 8000.
- Listens actively on `/api/generate_notes` and dynamically routes state to `/api/generate_quiz`.

### Frontend (`/ui`)
Powered natively by **React + Vite**.
- Highly decoupled, responsive `.jsx` components engineered over entirely Custom CSS glassmorphic layers. 
- Integrates `react-markdown` executing seamlessly without destructive page rerunning, isolating the RAG engine loaders independently.

---

## 🚀 Native Running Instructions

Because this relies upon decoupled architecture, it mandates **two actively independent terminal processes**.

### Step 1: Boot the AI Backend
In the primary project root:
```bash
# Activate your local Python VENV
.\venv\Scripts\Activate.ps1

# Initiate the Uvicorn/FastAPI Gateway Server
python main.py
```
*(Wait actively for `FastAPI initialization complete! Listening on Port 8000.`)*

### Step 2: Boot the React Client
Open an entirely separate terminal tab explicitly inside the `/ui` sector:
```bash
# Verify Directory Position
cd ui

# Fetch dependencies exclusively upon initial clone
npm install

# Initiate Web Gateway
npm run dev
```

### Step 3: Deployment Testing
Open `http://localhost:5173`. 
Search an arbitrary target in the gracefully pill-shaped bottom query box. You will simultaneously witness data flying through the semantic engine into visually-parsed Markdown notes on your native screen.

---

## 🔐 Environment Matrix
Maintain a strictly populated `.env` operating within the main directory:
```
GROQ_API_KEY=your_groq_key_here
HF_TOKEN=your_hugging_face_key_here
```
