# RAG Knowledge Assistant (MCP + FAISS)

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline exposed as a **Model Context Protocol (MCP)** server in Python (`>=3.11`, managed via `uv`). It extracts text from PDF documents, builds normalized sentence-transformer embeddings, indexes them with FAISS for inner-product semantic search, and serves a `search_rag_documents` tool via `FastMCP`.

---

## Project At a Glance

| Metric | Value | Details |
| :--- | :--- | :--- |
| **Package** | `rag-mcp-project` (`v0.1.0`) | Managed via `pyproject.toml` & `uv.lock` (`93` locked packages) |
| **Source Code** | `312` lines (`176` executable) | Split across 4 modules under `src/` (`7,005` bytes) |
| **Indexed PDF** | `51` pages (`15,443` words) | `data/GenAI_RAG_Roadmap_Interactive.pdf` (`333.3 KB`) |
| **Vector Chunks** | `168` chunks | `chunk_size=800`, `overlap=120`, avg `640.0` chars/chunk |
| **FAISS Index** | `IndexFlatIP` (`384`-dim) | Normalized `float32` embeddings via `all-MiniLM-L6-v2` |
| **MCP Tool** | `search_rag_documents` | `FastMCP("RAG Knowledge Assistant")` over stdio (`1 <= top_k <= 10`) |

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["data/*.pdf<br/>(51 pages)"] --> B["src/ingestion.py<br/>pypdf + 800/120 chunking"]
    B --> C["vector_store/chunks.json<br/>(168 chunks)"]
    C --> D["src/embeddings.py<br/>all-MiniLM-L6-v2 (384-d)"]
    D --> E["vector_store/faiss.index<br/>+ metadata.json"]
    E --> F["src/retrieval.py<br/>search_documents(query, top_k)"]
    F --> G["src/server.py<br/>FastMCP: search_rag_documents"]
```

---

## Visual Project Analytics

### 1. Module Breakdown & Chunk Length Distribution
![Python Source Module Breakdown and Chunk Length Distribution](assets/project_overview_bars.svg)

### 2. Chunks Extracted per PDF Page (Pages 1–51)
![Chunks Extracted per PDF Page](assets/chunks_per_page_chart.svg)

### 3. Tracked Artifact & Storage Footprint
![Tracked Artifact and Storage Footprint](assets/storage_footprint_chart.svg)

---

## Module Overview

| File | Total Lines | Code Lines | Key Responsibilities |
| :--- | :---: | :---: | :--- |
| [`src/ingestion.py`](src/ingestion.py) | `107` | `58` | `load_pdfs()`, `chunk_documents()`, `main()` — extracts PDF text per page and writes `chunks.json` |
| [`src/embeddings.py`](src/embeddings.py) | `77` | `45` | `generate_embeddings()` — encodes chunks (`batch_size=16`, L2-normalized) into `faiss.index` + `metadata.json` |
| [`src/retrieval.py`](src/retrieval.py) | `78` | `40` | `search_documents(query, top_k=3)` — embeds queries and retrieves top matching chunks with similarity scores |
| [`src/server.py`](src/server.py) | `50` | `33` | `search_rag_documents(query, top_k=3)` — validates inputs and serves formatted search results via `FastMCP` |

## Core Dependencies (`pyproject.toml`)

- **`mcp[cli]>=1.28,<2`** — `FastMCP` server and stdio transport
- **`sentence-transformers>=6.3.0`** — `all-MiniLM-L6-v2` embedding model
- **`faiss-cpu>=1.16.0`** — `IndexFlatIP` similarity search
- **`pypdf>=7.2.0`** — PDF text extraction
- **`numpy>=2.4.6`** — `float32` vector conversion

---

## Running the Project

```bash
# 1. Install dependencies
uv sync

# 2. (Optional) Re-run PDF ingestion & chunking
uv run python -m src.ingestion

# 3. (Optional) Re-generate embeddings & FAISS index
uv run python -m src.embeddings

# 4. Test CLI retrieval
uv run python -m src.retrieval

# 5. Start the MCP server (stdio)
uv run python -m src.server
```

> **Tip:** For an interactive HTML version of these charts with hover tooltips, open [`project_summary.html`](project_summary.html) locally in any web browser.
