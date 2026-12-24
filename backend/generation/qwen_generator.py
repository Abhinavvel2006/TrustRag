import httpx

from backend.config import (
    LLAMA_CPP_BASE_URL,
    LLAMA_CPP_TIMEOUT,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_MAX_EVIDENCE_CHARS,
)


SYSTEM_PROMPT = """
You are TrustRAG, a research paper analysis assistant.

Answer strictly using the supplied research-paper evidence.

Rules:
1. Do not introduce unsupported facts.
2. Cite supporting evidence using its evidence ID, such as [E1].
3. Preserve the meaning of the original research evidence.
4. If evidence is incomplete, explain what is missing.
5. If the evidence does not answer the question,
   explicitly state: "The available evidence is insufficient."
6. Never invent numerical values, citations, experiments,
   authors, or research findings.
7. Be clear, accurate, and academically appropriate.
"""


class QwenGenerator:

    def __init__(self):
        self.api_url = (
            f"{LLAMA_CPP_BASE_URL.rstrip('/')}/chat/completions"
        )

        self.timeout = LLAMA_CPP_TIMEOUT

    def generate(
        self,
        question: str,
        retrieved_chunks: list[dict]
    ) -> dict:

        if not question or not question.strip():
            raise ValueError("Research question cannot be empty.")

        if not retrieved_chunks:
            return {
                "answer": (
                    "The available evidence is insufficient "
                    "to answer this question."
                ),
                "citations": [],
                "evidence_count": 0,
            }

        evidence_sections = []
        citations = []

        for index, chunk in enumerate(retrieved_chunks, start=1):

            evidence_id = f"E{index}"

            text = chunk.get("text", "").strip()

            if not text:
                continue

            text = text[:LLM_MAX_EVIDENCE_CHARS]

            source = chunk.get("source", "Unknown source")
            page = chunk.get("page", "Unknown page")

            evidence_sections.append(
                f"""
[{evidence_id}]
Source: {source}
Page: {page}
Evidence:
{text}
"""
            )

            citations.append({
                "evidence_id": evidence_id,
                "source": source,
                "page": page,
                "chunk_id": chunk.get("chunk_id"),
            })

        if not evidence_sections:
            return {
                "answer": (
                    "The available evidence is insufficient "
                    "to answer this question."
                ),
                "citations": [],
                "evidence_count": 0,
            }

        evidence_context = "\n".join(evidence_sections)

        user_prompt = f"""
Research Question:
{question}

Supporting Evidence:
{evidence_context}

Answer the research question using only the supplied evidence.
Cite relevant evidence IDs in your answer.
If the evidence does not contain the answer, explicitly
state that the available evidence is insufficient.
"""

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            "temperature": LLM_TEMPERATURE,
            "max_tokens": LLM_MAX_TOKENS,
            "stream": False,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    self.api_url,
                    json=payload,
                )

            response.raise_for_status()

            data = response.json()

            print("\nDEBUG - Finish Reason:", data["choices"][0].get("finish_reason"))

            print("DEBUG - Usage:", data.get("usage"))

            print("DEBUG - Raw Answer:", repr(data["choices"][0]["message"].get("content")))

            answer = data["choices"][0]["message"]["content"].strip()

            return {
                "answer": answer,
                "citations": citations,
                "evidence_count": len(citations),
            }

        except httpx.TimeoutException as error:
            raise RuntimeError(
                "Qwen inference timed out. "
                "Check llama.cpp server and CPU performance."
            ) from error

        except httpx.HTTPError as error:
            raise RuntimeError(
                f"Qwen API request failed: {error}"
            ) from error

        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "Unexpected response received from Qwen API."
            ) from error
