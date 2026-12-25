# TrustRAG --- Complete Local Startup & Developer Guide

> **Purpose:** Complete day-to-day guide for starting, operating, and
> troubleshooting the TrustRAG local development environment on Windows.
>
> **Project:** TrustRAG --- Trustworthy Generative AI Research Assistant
> using Hybrid RAG and evidence-based answer verification.
>
> **Environment documented:** Windows, PowerShell, Python virtual
> environment, llama.cpp CPU server, Qwen2.5 3B Instruct GGUF + TrustRAG
> LoRA adapter, FastAPI.

------------------------------------------------------------------------

## Table of contents

1.  [System overview](#1-system-overview)
2.  [Project directory and important
    files](#2-project-directory-and-important-files)
3.  [Prerequisites and one-time
    setup](#3-prerequisites-and-one-time-setup)
4.  [Everyday startup procedure](#4-everyday-startup-procedure)
5.  [Start the Qwen llama.cpp server](#5-start-the-qwen-llamacpp-server)
6.  [Start the FastAPI backend](#6-start-the-fastapi-backend)
7.  [Verify both services](#7-verify-both-services)
8.  [Upload and index a research
    PDF](#8-upload-and-index-a-research-pdf)
9.  [Ask questions through the API](#9-ask-questions-through-the-api)
10. [PowerShell API examples](#10-powershell-api-examples)
11. [Understand the response](#11-understand-the-response)
12. [RAG pipeline execution flow](#12-rag-pipeline-execution-flow)
13. [Configuration reference](#13-configuration-reference)
14. [Shutdown procedure](#14-shutdown-procedure)
15. [Troubleshooting](#15-troubleshooting)
16. [Performance and memory
    guidance](#16-performance-and-memory-guidance)
17. [Current limitations and planned
    improvements](#17-current-limitations-and-planned-improvements)
18. [Daily startup checklist](#18-daily-startup-checklist)

------------------------------------------------------------------------

## 1. System overview

TrustRAG is a document-grounded research assistant. A user uploads a
research PDF, the backend extracts and indexes its text, and the user
can ask questions about the indexed document.

The current local development setup uses the following components:

  --------------------------------------------------------------------------------------
  Component               Technology                             Purpose
  ----------------------- -------------------------------------- -----------------------
  API backend             FastAPI                                Exposes
                                                                 document-ingestion and
                                                                 question-answering
                                                                 endpoints

  ASGI server             Uvicorn                                Runs the FastAPI
                                                                 application

  Local LLM runtime       llama.cpp                              Serves the local
                                                                 language model

  Base language model     Qwen2.5 3B Instruct                    Generates answers

  Fine-tuned adapter      TrustRAG LoRA                          Applies the project
                                                                 adapter to the base
                                                                 model

  Embeddings              BAAI/bge-small-en-v1.5                 Converts text and
                                                                 questions into vectors

  Vector search           FAISS                                  Retrieves semantically
                                                                 similar chunks

  Keyword search          BM25                                   Retrieves
                                                                 keyword-matching chunks

  Hybrid retrieval        Reciprocal Rank Fusion (RRF)           Combines dense and
                                                                 keyword search rankings

  Reranking               cross-encoder/ms-marco-MiniLM-L-6-v2   Reranks candidate
                                                                 evidence passages

  PDF extraction          PyMuPDF                                Extracts text from PDF
                                                                 pages

  Citation matching       Embedding similarity                   Matches answer claims
                                                                 to retrieved evidence
  --------------------------------------------------------------------------------------

### Local service ports

  Service                     Address                                  Port
  --------------------------- -------------------------------------- ------
  llama.cpp / Qwen            `http://127.0.0.1:8080`                  8080
  FastAPI                     `http://127.0.0.1:8000`                  8000
  Swagger API documentation   `http://127.0.0.1:8000/docs`             8000
  FastAPI OpenAPI schema      `http://127.0.0.1:8000/openapi.json`     8000

### Two-terminal architecture

Keep the two servers in separate PowerShell terminals:

``` text
PowerShell Terminal 1
    |
    +-- llama-server.exe
            |
            +-- Qwen2.5 3B GGUF
            +-- TrustRAG LoRA adapter
            +-- HTTP API :8080

PowerShell Terminal 2
    |
    +-- uvicorn
            |
            +-- FastAPI application :8000
                    |
                    +-- PDF ingestion
                    +-- Chunking
                    +-- FAISS vector retrieval
                    +-- BM25 keyword retrieval
                    +-- Hybrid search and reranking
                    +-- Qwen generation
                    +-- Citation matching
```

FastAPI sends generation requests to the Qwen server using the
OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1`.

------------------------------------------------------------------------

## 2. Project directory and important files

### Project root

``` text
D:\Abhinav\AI\AIML\TrustRag
```

### Important folders

``` text
TrustRag/
│
├── backend/
│   ├── api/
│   │   └── main.py
│   ├── config.py
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   └── chunker.py
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   ├── bm25_store.py
│   │   ├── hybrid_search.py
│   │   └── reranker.py
│   ├── generation/
│   │   └── qwen_generator.py
│   ├── verification/
│   │   └── citation_matcher.py
│   └── rag_pipeline.py
│
├── datasets/
│   └── uploads/
│
├── models/
│   ├── base_qwen/
│   │   └── qwen2.5-3b-instruct-q4_k_m.gguf
│   ├── best_adapter/
│   │   └── Original LoRA adapter files
│   ├── best_adapter_gguf/
│   │   └── trustrag-lora-f16.gguf
│   └── ...
│
├── tools/
│   └── llama-prebuilt/
│       └── llama-server.exe
│
├── Documentation/
├── experiments/
├── frontend/
├── tests/
├── .venv/
└── ...
```

This is a representative layout of the important components. Other
project files and folders may also exist.

### Important model files

**Base GGUF model**

``` text
models\base_qwen\qwen2.5-3b-instruct-q4_k_m.gguf
```

**LoRA GGUF adapter**

``` text
models\best_adapter_gguf\trustrag-lora-f16.gguf
```

**Original adapter**

``` text
models\best_adapter\
```

Keep the original adapter folder unchanged as the source adapter. The
GGUF adapter is the file used by the local llama.cpp server.

**Server executable**

``` text
tools\llama-prebuilt\llama-server.exe
```

------------------------------------------------------------------------

## 3. Prerequisites and one-time setup

The following setup is required before starting the servers.

### 3.1 Open the project directory

Open PowerShell:

``` powershell
cd D:\Abhinav\AI\AIML\TrustRag
```

Confirm the current directory:

``` powershell
Get-Location
```

### 3.2 Activate the Python virtual environment

``` powershell
.\.venv\Scripts\Activate.ps1
```

The terminal prompt should show `(.venv)`.

If PowerShell blocks script execution, allow activation for the current
PowerShell process only:

``` powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

This does not permanently change the machine-wide execution policy.

### 3.3 Confirm Python

``` powershell
python --version
```

Use the project's configured virtual environment. Do not create a new
environment or change Python versions as part of the normal startup
procedure.

### 3.4 Confirm the required files exist

Run from the project root:

``` powershell
Test-Path ".\tools\llama-prebuilt\llama-server.exe"
Test-Path ".\models\base_qwen\qwen2.5-3b-instruct-q4_k_m.gguf"
Test-Path ".\models\best_adapter_gguf\trustrag-lora-f16.gguf"
```

Each command should return:

``` text
True
```

If any command returns `False`, check the file location before starting
the server.

### 3.5 Check Python packages

If a Python dependency error appears, first confirm that `.venv` is
active. Then inspect installed packages:

``` powershell
python -m pip list
```

Do not reinstall all dependencies unnecessarily if the environment is
already working.

------------------------------------------------------------------------

## 4. Everyday startup procedure

Follow this order every time you start TrustRAG from a fresh session.

1.  Open PowerShell Terminal 1.
2.  Navigate to the TrustRAG project directory.
3.  Activate `.venv` if you will run Python commands in that terminal.
4.  Start the llama.cpp Qwen server.
5.  Leave Terminal 1 running.
6.  Open PowerShell Terminal 2.
7.  Navigate to the project directory.
8.  Activate `.venv`.
9.  Start FastAPI using Uvicorn.
10. Leave Terminal 2 running.
11. Check both health endpoints.
12. Open Swagger UI.
13. Upload and index the PDF.
14. Submit research questions.

**Important:** The Qwen server and FastAPI are separate processes. Both
must be running for question answering to work.

------------------------------------------------------------------------

## 5. Start the Qwen llama.cpp server

### 5.1 Open Terminal 1

``` powershell
cd D:\Abhinav\AI\AIML\TrustRag
```

### 5.2 Start the model server

Run the following command:

``` powershell
.\tools\llama-prebuilt\llama-server.exe `
  --model ".\models\base_qwen\qwen2.5-3b-instruct-q4_k_m.gguf" `
  --lora ".\models\best_adapter_gguf\trustrag-lora-f16.gguf" `
  --host 127.0.0.1 `
  --port 8080 `
  --ctx-size 2048 `
  --threads 4 `
  --threads-batch 4 `
  --batch-size 64 `
  --ubatch-size 32 `
  --parallel 1 `
  --n-gpu-layers 0
```

### 5.3 What the command options mean

  Option                Meaning
  --------------------- --------------------------------------------
  `--model`             Loads the Qwen2.5 3B base GGUF model
  `--lora`              Loads the TrustRAG LoRA GGUF adapter
  `--host 127.0.0.1`    Binds the server to the local machine
  `--port 8080`         Uses port 8080
  `--ctx-size 2048`     Sets the context window to 2048 tokens
  `--threads 4`         Uses four CPU threads for generation
  `--threads-batch 4`   Uses four CPU threads for batch processing
  `--batch-size 64`     Sets the logical batch size
  `--ubatch-size 32`    Sets the physical micro-batch size
  `--parallel 1`        Uses one parallel request slot
  `--n-gpu-layers 0`    Runs model layers on CPU

### 5.4 Keep the terminal open

Do not close Terminal 1 while using TrustRAG. The FastAPI generator
needs the Qwen server to answer requests.

### 5.5 Check Qwen health

Open a separate PowerShell window:

``` powershell
Invoke-RestMethod http://127.0.0.1:8080/health
```

The endpoint should return a healthy response when the server is ready.

The model's OpenAI-compatible API base URL is:

``` text
http://127.0.0.1:8080/v1
```

------------------------------------------------------------------------

## 6. Start the FastAPI backend

### 6.1 Open Terminal 2

``` powershell
cd D:\Abhinav\AI\AIML\TrustRag
```

### 6.2 Activate the environment

``` powershell
.\.venv\Scripts\Activate.ps1
```

### 6.3 Start Uvicorn

``` powershell
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

### 6.4 Keep the terminal open

Do not close Terminal 2 while using the API. The terminal displays
request logs and errors from FastAPI.

### 6.5 Open Swagger UI

Open this URL in your browser:

``` text
http://127.0.0.1:8000/docs
```

Swagger UI provides an interactive interface for the current API
endpoints.

------------------------------------------------------------------------

## 7. Verify both services

Run these commands from another PowerShell window.

### 7.1 Qwen health

``` powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8080/health"
```

### 7.2 FastAPI health

``` powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

The FastAPI health response includes fields similar to:

``` json
{
  "status": "ok",
  "service": "TrustRAG API",
  "pipeline_initialized": false,
  "document_indexed": false
}
```

The exact values depend on whether the pipeline has been initialized and
a document indexed in the current FastAPI process.

### 7.3 Check listening ports

``` powershell
Get-NetTCPConnection -State Listen -LocalPort 8000,8080
```

If the command returns listeners for both ports, both services have
bound their expected ports.

------------------------------------------------------------------------

## 8. Upload and index a research PDF

### Important: indexing is currently in memory

The current API stores the active pipeline and its document indexes in
the FastAPI process. Restarting FastAPI clears the in-memory document
index.

Therefore:

-   After starting FastAPI, upload the PDF again.
-   After restarting FastAPI, upload the PDF again.
-   Restarting only the Qwen server does not itself clear the FastAPI
    in-memory index.
-   Persistent index recovery across FastAPI restarts is a future
    improvement.

### 8.1 Open Swagger UI

``` text
http://127.0.0.1:8000/docs
```

### 8.2 Use the `/ingest` endpoint

1.  Find `POST /ingest`.
2.  Expand the endpoint.
3.  Select **Try it out**.
4.  Choose the research PDF from your computer.
5.  Select **Execute**.
6.  Review the response.

### 8.3 Current upload behavior

The current API:

-   Accepts PDF files only.
-   Rejects empty uploads.
-   Enforces a maximum upload size of 25 MB.
-   Saves the upload temporarily under `datasets/uploads`.
-   Extracts text from the PDF.
-   Splits extracted text into chunks.
-   Builds the dense vector index and BM25 index.
-   Removes the temporary uploaded file after processing.

The source identifier shown in the response may be a generated UUID
filename rather than the original PDF filename.

### 8.4 PDF extraction limitation

The current PDF loader extracts selectable text using PyMuPDF.
Scanned-only PDFs may fail because OCR has not yet been implemented.

If the PDF is image-only, use a text-based PDF or add an OCR stage in a
future implementation.

------------------------------------------------------------------------

## 9. Ask questions through the API

After successful indexing, use `POST /ask`.

### 9.1 Example request

``` json
{
  "question": "What are the main objectives of TrustRAG?"
}
```

### 9.2 Example multi-part research question

``` json
{
  "question": "What technologies and methods does TrustRAG use, and how does each contribute to reliable research question answering?"
}
```

### 9.3 Use Swagger UI

1.  Open `http://127.0.0.1:8000/docs`.
2.  Expand `POST /ask`.
3.  Select **Try it out**.
4.  Enter the JSON request.
5.  Select **Execute**.
6.  Review the answer and citations.

The question must be at least 3 characters and no longer than 2000
characters under the current request schema.

------------------------------------------------------------------------

## 10. PowerShell API examples

### 10.1 Check both health endpoints

``` powershell
$qwenHealth = Invoke-RestMethod "http://127.0.0.1:8080/health"
$apiHealth = Invoke-RestMethod "http://127.0.0.1:8000/health"

$qwenHealth
$apiHealth
```

### 10.2 Submit a question

``` powershell
$body = @{
    question = "What are the main objectives of TrustRAG?"
} | ConvertTo-Json

$response = Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/ask" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body

$response | ConvertTo-Json -Depth 10
```

### 10.3 Submit a different question

``` powershell
$body = @{
    question = "Explain the hybrid retrieval process used by TrustRAG."
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/ask" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

### 10.4 Upload a PDF using PowerShell

Swagger UI is the simplest current upload method. If you want to upload
through PowerShell, use the following example with a real local PDF
path:

``` powershell
$pdfPath = "D:\path\to\your\research-paper.pdf"

$form = @{
    file = Get-Item $pdfPath
}

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/ingest" `
    -Method Post `
    -Form $form
```

Replace the example path with the actual PDF path on your computer.

------------------------------------------------------------------------

## 11. Understand the response

The `/ask` endpoint returns a JSON response with fields similar to:

``` json
{
  "question": "What are the main objectives of TrustRAG?",
  "answer": "Generated answer based on retrieved evidence.",
  "citations": [
    {
      "evidence_id": "E1",
      "source": "uploaded-document.pdf",
      "page": 3,
      "chunk_id": 2
    }
  ],
  "evidence_count": 3,
  "verification_status": "matched",
  "retrieved_chunks": 3,
  "source": "uploaded-document.pdf"
}
```

The values above illustrate the response structure; actual values depend
on the uploaded document and retrieval results.

  -----------------------------------------------------------------------
  Field                               Description
  ----------------------------------- -----------------------------------
  `question`                          Submitted user question

  `answer`                            Generated response

  `citations`                         Evidence references associated with
                                      the answer

  `evidence_id`                       Evidence label used during answer
                                      generation

  `source`                            Source document identifier

  `page`                              PDF page number associated with the
                                      evidence

  `chunk_id`                          Internal chunk identifier

  `evidence_count`                    Number of evidence passages
                                      supplied to generation

  `verification_status`               Result of the current
                                      citation-matching procedure

  `retrieved_chunks`                  Number of chunks returned by
                                      retrieval
  -----------------------------------------------------------------------

### Important interpretation of `verification_status`

The current citation matcher uses embedding similarity between answer
claims and evidence passages. A status such as `matched` means that the
system found similarity matches under its configured threshold.

It does **not** establish logical entailment or guarantee that the
evidence proves every claim. Stronger entailment-based or model-assisted
verification is a planned improvement.

------------------------------------------------------------------------

## 12. RAG pipeline execution flow

The current backend follows this general workflow.

``` text
Research PDF
     |
     v
PDF text extraction
     |
     v
Token-based chunking
     |
     +-----------------------------+
     |                             |
     v                             v
Embedding generation            BM25 indexing
     |                             |
     v                             |
FAISS vector index                 |
     |                             |
     +-------------+---------------+
                   |
                   v
             Hybrid retrieval
             (RRF combination)
                   |
                   v
              Cross-encoder
                 reranking
                   |
                   v
             Top evidence chunks
                   |
                   v
           Qwen2.5 + LoRA adapter
                   |
                   v
             Generated answer
                   |
                   v
          Claim/citation matching
                   |
                   v
          Answer + citations + status
```

### 12.1 PDF ingestion

The PDF loader extracts text page by page and preserves page and source
metadata.

### 12.2 Chunking

The chunker splits extracted text into token-based chunks. Current
configuration:

-   Chunk size: 500 tokens.
-   Chunk overlap: 100 tokens.

### 12.3 Dense retrieval

The embedding model converts document chunks and user queries into
vectors. FAISS uses normalized embeddings with inner-product search,
corresponding to cosine similarity.

### 12.4 Keyword retrieval

BM25 retrieves passages based on lexical term matching.

### 12.5 Hybrid retrieval

The system combines dense and BM25 rankings using Reciprocal Rank Fusion
(RRF).

### 12.6 Reranking

The cross-encoder reranker scores candidate passages against the user's
question and selects the final evidence.

### 12.7 Answer generation

The Qwen model receives the question and selected evidence. Its prompt
instructs it to answer from supplied evidence and use evidence labels
for citations.

### 12.8 Citation matching

The citation matcher associates answer claims with evidence passages
using embedding similarity. This stage needs stronger verification
before the project can claim that every citation logically supports its
claim.

------------------------------------------------------------------------

## 13. Configuration reference

The main configuration file is:

``` text
backend\config.py
```

Current known configuration values:

``` python
LLM_PROVIDER = "llama_cpp"
LLAMA_CPP_BASE_URL = "http://127.0.0.1:8080/v1"
LLAMA_CPP_TIMEOUT = 300

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 384
LLM_MAX_EVIDENCE_CHARS = 1500

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

DENSE_TOP_K = 5
BM25_TOP_K = 5
FINAL_TOP_K = 3
```

> These values reflect the latest settings discussed for the local
> development setup. Confirm the actual values in `backend/config.py` if
> the file has changed.

### Configuration descriptions

  Setting                    Purpose
  -------------------------- ------------------------------------------------
  `LLM_PROVIDER`             Selects the generation provider
  `LLAMA_CPP_BASE_URL`       OpenAI-compatible local model API
  `LLAMA_CPP_TIMEOUT`        HTTP request timeout for generation
  `LLM_TEMPERATURE`          Controls generation randomness
  `LLM_MAX_TOKENS`           Maximum generated response tokens
  `LLM_MAX_EVIDENCE_CHARS`   Character limit applied to evidence text
  `EMBEDDING_MODEL`          Sentence embedding model
  `CHUNK_SIZE`               Number of tokens per chunk
  `CHUNK_OVERLAP`            Overlap between neighboring chunks
  `DENSE_TOP_K`              Dense retrieval candidate count
  `BM25_TOP_K`               BM25 retrieval candidate count
  `FINAL_TOP_K`              Final evidence count after retrieval/reranking

When changing Python configuration or prompt code, restart the **FastAPI
process** so the updated Python modules are loaded. When changing
model-server command-line settings or replacing GGUF model files,
restart **llama-server** as well.

------------------------------------------------------------------------

## 14. Shutdown procedure

Stop the services gracefully.

### Stop Qwen

Go to Terminal 1 and press:

``` text
Ctrl + C
```

### Stop FastAPI

Go to Terminal 2 and press:

``` text
Ctrl + C
```

Do not force-close terminals while a request is being processed unless
the server is unresponsive.

### Restart behavior

  -----------------------------------------------------------------------
  Action                              What happens
  ----------------------------------- -----------------------------------
  Stop and restart llama-server       Qwen process restarts; FastAPI
                                      process remains active

  Stop and restart FastAPI            Python backend restarts and
                                      in-memory document index is cleared

  Restart both servers                Both processes restart; upload and
                                      index the PDF again

  Close the browser                   Does not stop either server
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## 15. Troubleshooting

### 15.1 `llama-server.exe` is not recognized or not found

Confirm you are in the project root:

``` powershell
Get-Location
```

Check the executable:

``` powershell
Test-Path ".\tools\llama-prebuilt\llama-server.exe"
```

If it returns `False`, verify the extracted prebuilt release location.

### 15.2 Base model file not found

``` powershell
Test-Path ".\models\base_qwen\qwen2.5-3b-instruct-q4_k_m.gguf"
```

Check the path and filename.

### 15.3 LoRA adapter file not found

``` powershell
Test-Path ".\models\best_adapter_gguf\trustrag-lora-f16.gguf"
```

Check that the converted GGUF adapter exists. Do not overwrite or delete
the original adapter folder.

### 15.4 Port 8080 already in use

Check the process listening on port 8080:

``` powershell
Get-NetTCPConnection -State Listen -LocalPort 8080
```

Do not start a second llama-server instance on the same port. If an
existing server is already running, use that instance or stop it cleanly
before restarting.

### 15.5 Port 8000 already in use

``` powershell
Get-NetTCPConnection -State Listen -LocalPort 8000
```

Check whether Uvicorn is already running before starting another
instance.

### 15.6 FastAPI cannot connect to Qwen

Check:

1.  Is Terminal 1 still running?
2.  Does `http://127.0.0.1:8080/health` respond?
3.  Does `backend/config.py` contain the correct base URL?

Expected configuration:

``` python
LLAMA_CPP_BASE_URL = "http://127.0.0.1:8080/v1"
```

### 15.7 `/ask` says a PDF must be uploaded first

The active FastAPI process has no indexed document. Open `/docs`, run
`/ingest`, and then retry `/ask`.

### 15.8 PDF ingestion fails

Check:

-   The file has a `.pdf` extension.
-   The file is not empty.
-   The file is no larger than 25 MB.
-   The PDF is not password-protected.
-   The PDF contains extractable text.
-   The FastAPI terminal logs show no extraction or indexing error.

### 15.9 Answer is too short or incomplete

A successful HTTP 200 response does not guarantee a complete answer.

Check:

-   Whether retrieved chunks contain the information needed to answer
    the question.
-   Whether the evidence supplied to Qwen is truncated.
-   Whether the prompt asks for each part of a multi-part question to be
    answered.
-   Whether the model uses the available evidence fully.
-   Whether the final answer token limit is sufficient.

For diagnosis, inspect the retrieved evidence printed by the RAG
pipeline before changing retrieval settings.

### 15.10 Citation status is `unverified` or `partially_supported`

Inspect the retrieved passages and the claim-to-evidence similarity
scores. Similarity matching is not a proof of entailment. Do not treat a
matching status as a guarantee of factual correctness.

------------------------------------------------------------------------

## 16. Performance and memory guidance

The current HP development machine has approximately 8 GB of physical
RAM and uses CPU inference for the local Qwen model.

Recommended operating practices:

-   Run one llama-server instance only.
-   Keep `--parallel 1`.
-   Close unnecessary applications while generating answers.
-   Avoid loading multiple large embedding or language models at the
    same time.
-   Monitor available memory in Task Manager.
-   Stop the local model if the machine becomes unresponsive or free RAM
    falls below approximately 500 MB.
-   Expect CPU generation to be slower than GPU inference.

Do not disable Windows Defender, memory compression, or the page file to
make the model run. Do not assume that a GPU acceleration option will
work without compatible hardware and runtime support.

------------------------------------------------------------------------

## 17. Current limitations and planned improvements

The following are known development considerations, not claims that
these features are already implemented.

  -----------------------------------------------------------------------
  Area                    Current state           Planned improvement
  ----------------------- ----------------------- -----------------------
  PDF ingestion           Text extraction from    OCR for scanned PDFs
                          PDFs                    

  Index persistence       In-memory active index  Save and reload indexes
                                                  across API restarts

  Retrieval               FAISS + BM25 + RRF      Evaluate retrieval
                                                  quality and tune
                                                  candidate counts

  Reranking               Cross-encoder reranker  Evaluate ranking
                                                  quality on a benchmark

  Generation              Local Qwen2.5 3B + LoRA Improve completeness
                                                  and factual accuracy

  Citations               Embedding similarity    Stronger claim-level
                          matching                entailment verification

  API                     Local FastAPI endpoints Authentication,
                                                  authorization, rate
                                                  limits and hardened
                                                  error handling

  Frontend                Development work        Connect UI to ingestion
                          remains                 and question endpoints

  Deployment              Local development       Prepare production
                                                  deployment and
                                                  monitoring
  -----------------------------------------------------------------------

### Important development note

The backend is operational in the current local setup, but the quality
of generated answers and the strength of citation verification still
need evaluation. Do not describe the current similarity-based citation
matcher as a fully reliable factual verification system.

------------------------------------------------------------------------

## 18. Daily startup checklist

Use this checklist whenever starting TrustRAG.

### Terminal 1 --- Qwen model server

-   [ ] Open PowerShell.
-   [ ] Navigate to `D:\Abhinav\AI\AIML\TrustRag`.
-   [ ] Confirm model and adapter files exist.
-   [ ] Start `llama-server.exe` with the documented command.
-   [ ] Keep the terminal open.
-   [ ] Check `http://127.0.0.1:8080/health`.

### Terminal 2 --- FastAPI backend

-   [ ] Open a second PowerShell window.
-   [ ] Navigate to the project directory.
-   [ ] Activate `.venv`.
-   [ ] Start Uvicorn.
-   [ ] Keep the terminal open.
-   [ ] Check `http://127.0.0.1:8000/health`.

### Browser --- Document and question workflow

-   [ ] Open `http://127.0.0.1:8000/docs`.
-   [ ] Upload the research PDF using `POST /ingest`.
-   [ ] Confirm indexing succeeded.
-   [ ] Submit a question using `POST /ask`.
-   [ ] Review the answer, evidence count and citations.
-   [ ] Inspect retrieved evidence if the answer is incomplete.

------------------------------------------------------------------------

## Quick reference --- Commands to copy

### Terminal 1: Start Qwen

``` powershell
cd D:\Abhinav\AI\AIML\TrustRag

.\tools\llama-prebuilt\llama-server.exe `
  --model ".\models\base_qwen\qwen2.5-3b-instruct-q4_k_m.gguf" `
  --lora ".\models\best_adapter_gguf\trustrag-lora-f16.gguf" `
  --host 127.0.0.1 `
  --port 8080 `
  --ctx-size 2048 `
  --threads 4 `
  --threads-batch 4 `
  --batch-size 64 `
  --ubatch-size 32 `
  --parallel 1 `
  --n-gpu-layers 0
```

### Terminal 2: Start FastAPI

``` powershell
cd D:\Abhinav\AI\AIML\TrustRag
.\.venv\Scripts\Activate.ps1
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

### Health checks

``` powershell
Invoke-RestMethod "http://127.0.0.1:8080/health"
Invoke-RestMethod "http://127.0.0.1:8000/health"
```

### API documentation

``` text
http://127.0.0.1:8000/docs
```

### Stop both servers

Press `Ctrl + C` in each server terminal.

------------------------------------------------------------------------

**Document:** `Documentation/TrustRAG_Startup_Guide.md`\
**Project:** TrustRAG\
**Document type:** Local development and operations guide\
**Maintenance:** Update this guide whenever model paths, startup
commands, configuration values, or API behavior change.
