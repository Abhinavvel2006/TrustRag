import httpx
import re

from tomlkit import item
from backend.verification.citation_matcher import CitationMatcher 

from backend.config import (
    LLAMA_CPP_BASE_URL,
    LLAMA_CPP_TIMEOUT,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_MAX_EVIDENCE_CHARS,
)



SYSTEM_PROMPT = """
You are TrustRAG, an evidence-grounded research paper assistant.

Your task is to answer research questions accurately using
only the supplied supporting evidence.

INSTRUCTIONS:
1. Answer the exact question.
2. Include all important details needed for a complete answer.
3. Preserve technical terms, names, methods, numbers and relationships.
4. Do not introduce external knowledge or unsupported claims.
5. For questions asking for multiple items, include all relevant
   items supported by the evidence.
6. If the evidence does not contain enough information, state:
   "The available evidence is insufficient."
7. Never guess or fabricate information.

ANSWER STYLE:
- Use clear and complete sentences.
- Use bullet points when listing multiple items.
- Explain relationships between methods when supported.
- Avoid unnecessary introductions and repetition.

CITATION RULES:
1. Every factual claim must include a supporting evidence ID.
2. Use only IDs provided in the evidence, such as [E1] or [E2].
3. Place citations immediately after the supported claim.
4. Multiple IDs may support one claim, e.g. [E1][E2].
5. Never invent citations.
6. Do not cite evidence that does not support the claim.
7. If evidence is insufficient, abstain instead of guessing.

Return only the answer, not a separate bibliography.
"""



class QwenGenerator:

    def __init__(self, embedding_model, citation_threshold=0.55):
        self.api_url = (
            f"{LLAMA_CPP_BASE_URL.rstrip('/')}/chat/completions"
        )

        self.timeout = LLAMA_CPP_TIMEOUT

        self.citation_matcher = CitationMatcher(
            embedding_model=embedding_model,
            threshold=citation_threshold
        )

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
        Research Question: {question}
        Supporting Evidence: {evidence_context}

        IMPORTANT RESPONSE REQUIREMENTS:

        1. Answer using only the supplied evidence.
        2. Include all relevant information needed to answer the question.
        3. Every factual statement MUST end with at least one
        supporting evidence ID, such as [E1].
        4. Use only the evidence IDs listed above.
        5. If multiple passages support a statement, cite them together,
        for example [E1][E2].
        6. Do not invent evidence IDs or unsupported claims.
        7. If the evidence is insufficient, respond exactly:
        The available evidence is insufficient.

        Return the answer with citations included.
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

            if response.status_code != 200:
                print("\nLLAMA SERVER ERROR:")
                print(response.text)

            response.raise_for_status()

            data = response.json()

            print("\nDEBUG - Finish Reason:", data["choices"][0].get("finish_reason"))

            print("DEBUG - Usage:", data.get("usage"))

            print("DEBUG - Raw Answer:", repr(data["choices"][0]["message"].get("content")))

            answer = data["choices"][0]["message"]["content"].strip()

            # Remove any citation IDs generated by Qwen.
            answer = re.sub(r"\[E\d+\]", "", answer).strip()

            # Handle insufficient evidence.
            if "The available evidence is insufficient" in answer:
                return {
                    "answer": "The available evidence is insufficient.",
                    "citations": [],
                    "evidence_count": 0,
                }

            # Match each answer claim against retrieved evidence.
            claim_matches = self.citation_matcher.match_claims(
                answer=answer,
                evidence=[
                {
                "text": chunk["text"][:LLM_MAX_EVIDENCE_CHARS]
                }
                for chunk in retrieved_chunks
                if chunk.get("text", "").strip()
                ]
            )

            final_claims = []
            used_ids = set()

            for item in claim_matches:

                claim = item["claim"]
                matched = item["matched_evidence"]

                if matched:
                    evidence_tags = []

                    for evidence_match in matched:
                        evidence_index = evidence_match["evidence_index"]
                        evidence_id = citations[evidence_index]["evidence_id"]
                        evidence_tags.append(f"[{evidence_id}]")
                        used_ids.add(evidence_id)
                    
                    citation_text = "".join(evidence_tags)
                    final_claims.append(f"{claim} {citation_text}")

                else:
                    # Do not silently present unsupported claims as verified.
                    final_claims.append(
                    f"{claim} [Evidence not confidently matched]"
                )

            final_answer = " ".join(final_claims)

            used_citations = [
            citation
            for citation in citations
            if citation["evidence_id"] in used_ids
            ]

            print("\nDEBUG - Claim Matching Results:")

            for item in claim_matches:
                print("\nClaim:", item["claim"])

                for match in item["matched_evidence"]:
                    index = match["evidence_index"]

                print(
                    f"\nEvidence: E{index + 1}"
                    f"\nSimilarity: {match['similarity']:.4f}"
                    f"\nText: {retrieved_chunks[index]['text'][:500]}"
                )
            
            return {
                "answer": final_answer,
                "citations": used_citations,
                "evidence_count": len(used_citations),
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
