from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Project directories
DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
EXPERIMENT_DIR = BASE_DIR / "experiments"

# --------------------------------
# Local LLM configuration
# --------------------------------

LLM_PROVIDER = "llama_cpp"

# llama.cpp OpenAI-compatible API
LLAMA_CPP_BASE_URL = "http://127.0.0.1:8080/v1"
LLAMA_CPP_TIMEOUT = 300

LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024
LLM_MAX_EVIDENCE_CHARS = 2000

# Ollama fallback configuration
OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:3b"

# --------------------------------
# Embedding configuration
# --------------------------------

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# --------------------------------
# Retrieval configuration
# --------------------------------

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
DENSE_TOP_K = 5
BM25_TOP_K = 5
FINAL_TOP_K = 5

# --------------------------------
# Create directories if missing
# --------------------------------

for directory in [DATASET_DIR, MODEL_DIR, EXPERIMENT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
