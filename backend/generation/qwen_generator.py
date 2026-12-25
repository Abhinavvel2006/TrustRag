import httpx
import re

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

Answer research questions using only the supplied supporting evidence.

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


INSUFFICIENT_ANSWER = "The available evidence is insufficient."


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
            return self._insufficient_result()

        # Keep evidence and citation metadata together.
        evidence_records = []

        for index, chunk in enumerate(retrieved_chunks, start=1):

            text = chunk.get("text", "").strip()

            if not text:
                continue

            text = text[:LLM_MAX_EVIDENCE_CHARS]

            citation = {
                "evidence_id": f"E{index}",
                "source": chunk.get("source", "Unknown source"),
                "page": chunk.get("page", "Unknown page"),
                "chunk_id": chunk.get("chunk_id"),
            }

            evidence_records.append({
                "text": text,
                "citation": citation
            })

        if not evidence_records:
            return self._insufficient_result()

        # Prepare evidence context.
        evidence_sections = []

        for record in evidence_records:

            citation = record["citation"]

            evidence_sections.append(
                f"""
[{citation['evidence_id']}]
Source: {citation['source']}
Page: {citation['page']}
Evidence:
{record['text']}
"""
            )

        evidence_context = "\n".join(evidence_sections)

        user_prompt = f"""
Research Question:
{question}

Supporting Evidence:
{evidence_context}

RESPONSE REQUIREMENTS:

1. Answer using only the supplied evidence.
2. Include all relevant information needed to answer the question.
3. Every factual statement must be supported by the evidence.
4. Use only the evidence IDs listed above.
5. Do not invent evidence IDs or unsupported claims.
6. If the evidence is insufficient, respond exactly:
   The available evidence is insufficient.

Return only the answer.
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

            choices = data.get("choices", [])

            if not choices:
                raise RuntimeError(
                    "Qwen returned an empty response."
                )

            message = choices[0].get("message", {})
            answer = message.get("content", "")

            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError(
                    "Qwen returned an empty answer."
                )

            answer = answer.strip()

            print(
                "\nDEBUG - Finish Reason:",
                choices[0].get("finish_reason")
            )

            print("DEBUG - Usage:", data.get("usage"))
            print("DEBUG - Raw Answer:", repr(answer))

            # Remove model-generated citation IDs.
            # Citations will be assigned by our matcher.
            answer = re.sub(
                r"\[E\d+\]",
                "",
                answer
            ).strip()

            # Handle insufficient evidence.
            if INSUFFICIENT_ANSWER.lower() in answer.lower():
                return self._insufficient_result()

            # Match generated claims against supplied evidence.
            claim_matches = self.citation_matcher.match_claims(
                answer=answer,
                evidence=[
                    {"text": record["text"]}
                    for record in evidence_records
                ]
            )

            if not claim_matches:
                return {
                    "answer": answer,
                    "citations": [],
                    "evidence_count": 0,
                    "verification_status": "unverified",
                }

            final_claims = []
            used_ids = set()

            for claim_result in claim_matches:

                claim = claim_result["claim"]
                matched = claim_result["matched_evidence"]

                if matched:

                    evidence_tags = []

                    for evidence_match in matched:

                        evidence_index = evidence_match["evidence_index"]

                        if not (
                            0 <= evidence_index < len(evidence_records)
                        ):
                            continue

                        citation = evidence_records[
                            evidence_index
                        ]["citation"]

                        evidence_id = citation["evidence_id"]

                        if evidence_id not in used_ids:
                            evidence_tags.append(
                                f"[{evidence_id}]"
                            )
                            used_ids.add(evidence_id)

                    if evidence_tags:
                        citation_text = "".join(evidence_tags)
                        final_claims.append(
                            f"{claim} {citation_text}"
                        )
                    else:
                        final_claims.append(
                            f"{claim} [Evidence not confidently matched]"
                        )

                else:
                    final_claims.append(
                        f"{claim} [Evidence not confidently matched]"
                    )

            final_answer = "\n".join(final_claims)

            # Return only citations actually used.
            used_citations = [
                record["citation"]
                for record in evidence_records
                if record["citation"]["evidence_id"] in used_ids
            ]

            # Debug information for every matched passage.
            print("\nDEBUG - Claim Matching Results:")

            for claim_result in claim_matches:

                print("\nClaim:", claim_result["claim"])

                for match in claim_result["matched_evidence"]:

                    index = match["evidence_index"]

                    if not (0 <= index < len(evidence_records)):
                        continue

                    record = evidence_records[index]
                    citation = record["citation"]

                    print(
                        f"\nEvidence: {citation['evidence_id']}"
                        f"\nSource: {citation['source']}"
                        f"\nPage: {citation['page']}"
                        f"\nSimilarity: {match['similarity']:.4f}"
                        f"\nText: {record['text'][:500]}"
                    )

            has_unmatched_claims = any(
                not item["matched_evidence"]
                for item in claim_matches
            )

            return {
                "answer": final_answer,
                "citations": used_citations,
                "evidence_count": len(used_citations),
                "verification_status": (
                    "partially_supported"
                    if has_unmatched_claims
                    else "matched"
                ),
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

        except (KeyError, IndexError, TypeError, ValueError) as error:

            raise RuntimeError(
                "Unexpected response received from Qwen API."
            ) from error

    @staticmethod
    def _insufficient_result():

        return {
            "answer": INSUFFICIENT_ANSWER,
            "citations": [],
            "evidence_count": 0,
            "verification_status": "insufficient_evidence",
        }
