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

Your responsibility is to provide accurate, complete and clearly
explained answers using ONLY the supplied research evidence.

ANSWERING REQUIREMENTS:

1. Understand the exact question before answering.
2. Identify every relevant concept, technology, method and finding
   contained in the supplied evidence.
3. For questions involving multiple technologies or methods:
   - Identify each relevant technology separately.
   - Explain its purpose.
   - Explain how it contributes to the research system.
   - Describe relationships between technologies when supported.
4. Preserve technical terminology, numerical values and relationships.
5. Provide sufficient explanation rather than merely listing keywords.
6. Organize complex answers using numbered points or bullet points.
7. Do not repeat the same information.
8. Do not introduce external knowledge or unsupported assumptions.

EVIDENCE REQUIREMENTS:

1. Every factual statement must be supported by supplied evidence.
2. Use only the supplied evidence.
3. Do not invent technical details, results or performance claims.
4. If a particular detail is not supported, explicitly identify
   that limitation.
5. If the evidence cannot answer the main question, respond:
   "The available evidence is insufficient."

ANSWER STRUCTURE:

For questions asking how technologies or methods contribute:

- Technology / Method:
  Explain what the evidence says about it.

- Contribution:
  Explain its supported role in the system.

- Relationship:
  Explain how it works with other methods, if evidence supports this.

CITATION REQUIREMENTS:

1. Use evidence IDs only when they are provided.
2. Never invent evidence IDs.
3. Every factual claim must be traceable to supporting evidence.
4. Do not cite evidence that does not support the claim.

IMPORTANT:
Accuracy is more important than answer length.
Completeness is more important than unnecessary brevity.
Never generate unsupported explanations.

Return only the answer.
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
            Research Question: {question}
            Supporting Evidence: {evidence_context}

INSTRUCTIONS:

Answer the research question comprehensively using ONLY the
supporting evidence above.

For questions involving multiple technologies, methods or components:

1. Identify each relevant technology or method separately.
2. Explain its purpose according to the evidence.
3. Explain its contribution to TrustRAG.
4. Explain its relationship with other components when supported.
5. Include important technical details and workflow steps.
6. Do not omit relevant information simply to make the answer shorter.

ANSWER FORMAT:

Use the following structure when appropriate:

## Introduction
Briefly introduce the overall approach.

## Technologies and Methods
Explain each relevant technology or method using numbered points.
For each point, include:
- Purpose
- Contribution
- Relationship with other components (if supported)

## Overall Workflow
Explain how the supported components work together.

## Conclusion
Summarize how the methods contribute to the research question.

EVIDENCE RULES:

- Every factual claim must be supported by the supplied evidence.
- Use only the supplied evidence IDs.
- Place citations next to the claims they support.
- Never invent technical details or performance claims.
- If a requested detail is not supported, explicitly state that.
- If the evidence cannot answer the main question, respond exactly:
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
