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

IMPLEMENTATION STATUS REQUIREMENTS:

1. Distinguish between:
   - Implemented features
   - Proposed architecture or planned features
   - Experimental configurations
   - Literature review topics

2. Never describe a proposed method or literature review topic
   as an implemented feature.

3. Explain only the technologies and methods supported by
   the supplied evidence.

4. Do not repeat generic explanations for different technologies.
   Each technology must have its own specific, evidence-supported
   purpose and contribution.

5. If the evidence identifies a technology but does not explain
   its exact contribution, explicitly state that limitation.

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
Research Question:
{question}

Supporting Evidence:
{evidence_context}

TASK:
Produce a structured technical answer to the research question.

IMPORTANT:
The answer must explain the technologies and methods individually.
Do not stop after writing the introduction.

CLASSIFY THE EVIDENCE:

A. Implemented or included system features.
B. Proposed or experimental methods.
C. Literature review topics.

Do not describe category B or C as implemented features.

ANSWER STRUCTURE:

## 1. Introduction
Explain what TrustRAG is and its research objective.

## 2. Implemented Technologies and Methods

Explain each supported component separately:

- PDF ingestion and text extraction
- Page-aware chunking
- Embedding generation and FAISS
- BM25 keyword retrieval
- Hybrid retrieval and Reciprocal Rank Fusion
- Cross-encoder reranking
- LLM-based answer generation
- Source and page-level citations
- Claim-level evidence matching

For each component explain:
- Purpose
- How TrustRAG uses it
- Its contribution to reliable research question answering

Only include components supported by the supplied evidence.
Combine related components when the evidence does not explain them separately.

## 3. Proposed and Research Methods

Identify proposed configurations and literature review topics separately.

Mention Natural Language Inference, selective prediction,
uncertainty estimation and evidence-based abstention only as
research topics unless the evidence confirms implementation.

## 4. Overall Workflow

Explain the supported workflow from PDF ingestion
to retrieval, generation and citation matching.

## 5. Conclusion

Summarize the contribution of the implemented components.

GENERATION RULES:

1. Write a meaningful explanation, not just a list.
2. Do not repeat technologies or descriptions.
3. Use specific details from the evidence.
4. Do not invent algorithms, results or performance improvements.
5. Cite factual statements using the supplied evidence IDs.
6. If a component's exact implementation is not documented,
   explicitly mention that limitation.
7. Complete every section before ending the answer.
8. Do not stop after the introduction.

Return only the structured answer.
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
                print("\nDEBUG - MODEL RETURNED INSUFFICIENT EVIDENCE")
                print("Answer:", repr(answer))
                print("Evidence records:", len(evidence_records))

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

            print("\nDEBUG - FINAL GENERATOR RESULT")
            print("Verification status:", (
                "partially_supported"
                if has_unmatched_claims
                else "matched"
            ))
            print("Used citations:", len(used_citations))
            print("Final answer:", final_answer[:1000])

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
