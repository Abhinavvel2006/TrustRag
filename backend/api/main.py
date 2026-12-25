import logging
import threading
import uuid

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.config import DATASET_DIR
from backend.rag_pipeline import RAGPipeline


# --------------------------------------------------
# Application configuration
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TrustRAG")

app = FastAPI(
    title="TrustRAG API",
    description="Evidence-grounded research paper question answering API",
    version="1.0.0",
)

MAX_PDF_SIZE = 25 * 1024 * 1024  # 25 MB

pipeline = None
pipeline_lock = threading.Lock()


# --------------------------------------------------
# Request models
# --------------------------------------------------

class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=2000,
        description="Research question about the indexed PDF",
    )


# --------------------------------------------------
# Pipeline management
# --------------------------------------------------

def get_pipeline():
    global pipeline

    if pipeline is None:
        logger.info("Initializing TrustRAG pipeline...")
        pipeline = RAGPipeline()

    return pipeline

def ingest_document(file_path: str):
    with pipeline_lock:
        rag = get_pipeline()
        return rag.ingest_pdf(file_path)


def answer_question(question: str):
    with pipeline_lock:
        rag = get_pipeline()

        if not rag.is_indexed:
            raise RuntimeError(
                "Upload and index a PDF before asking questions."
            )

        return rag.ask(question)

# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "TrustRAG API",
        "pipeline_initialized": pipeline is not None,
        "document_indexed": (
            pipeline.is_indexed if pipeline else False
        ),
    }


# --------------------------------------------------
# PDF ingestion endpoint
# --------------------------------------------------

@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported.",
        )

    upload_dir = DATASET_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Generate a safe server-side filename.
    temp_path = upload_dir / f"{uuid.uuid4().hex}.pdf"

    try:
        total_size = 0

        with open(temp_path, "wb") as output_file:

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_PDF_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF exceeds the 25 MB upload limit.",
                    )

                output_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty.",
            )

        result = await run_in_threadpool(
            ingest_document,
            str(temp_path),
        )

        return {
            "message": "PDF indexed successfully.",
            **result,
        }

    except HTTPException:
        raise

    except Exception as error:
        logger.exception("PDF ingestion failed.")

        raise HTTPException(
            status_code=500,
            detail=f"PDF ingestion failed: {error}",
        ) from error

    finally:
        await file.close()

        if temp_path.exists():
            temp_path.unlink()


# --------------------------------------------------
# Question answering endpoint
# --------------------------------------------------

@app.post("/ask")
async def ask_question(request: QuestionRequest):

    try:
        result = await run_in_threadpool(
            answer_question,
            request.question,
        )

        return result

    except RuntimeError as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("Question answering failed.")

        raise HTTPException(
            status_code=500,
            detail="Question answering failed.",
        ) from error
