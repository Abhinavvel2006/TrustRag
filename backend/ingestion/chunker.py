from transformers import AutoTokenizer
from backend.config import EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

def create_chunks(pages: list[dict]) -> list[dict]:
    chunks = []
    chunk_id = 0

    step = CHUNK_SIZE - CHUNK_OVERLAP

    if step <= 0:
        raise ValueError("CHUNK_SIZE must be greater than CHUNK_OVERLAP")

    for page_data in pages:
        text = page_data["text"]

        tokens = tokenizer.encode(
            text,
            add_special_tokens=False
        )

        for start in range(0, len(tokens), step):
            token_chunk = tokens[start:start + CHUNK_SIZE]

            if not token_chunk:
                continue

            chunk_text = tokenizer.decode(
                token_chunk,
                skip_special_tokens=True
            ).strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "page": page_data["page"],
                    "source": page_data["source"]
                })

                chunk_id += 1

            if start + CHUNK_SIZE >= len(tokens):
                break

    return chunks
