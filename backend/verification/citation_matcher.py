import re
import numpy as np


class CitationMatcher:

    def __init__(
        self,
        embedding_model,
        threshold=0.55,
        max_matches=3
    ):
        self.model = embedding_model
        self.threshold = threshold
        self.max_matches = max_matches

    def split_claims(self, answer):
        """Split an answer into individual sentences."""

        sentences = re.split(
            r'(?<=[.!?])\s+',
            answer.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def match_claims(self, answer, evidence):
        """
        Match each answer sentence against multiple
        retrieved evidence passages using cosine similarity.
        """

        claims = self.split_claims(answer)

        if not claims or not evidence:
            return []

        claim_embeddings = self.model.encode(
            claims,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        evidence_texts = [
            item["text"] for item in evidence
        ]

        evidence_embeddings = self.model.encode(
            evidence_texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        similarities = np.matmul(
            claim_embeddings,
            evidence_embeddings.T
        )

        results = []

        for claim, scores in zip(claims, similarities):

            # Sort evidence by similarity, highest first.
            ranked_indices = np.argsort(scores)[::-1]

            matched_evidence = []

            for index in ranked_indices:

                score = float(scores[index])

                if score < self.threshold:
                    continue

                matched_evidence.append({
                    "evidence_index": int(index),
                    "similarity": score
                })

                if len(matched_evidence) >= self.max_matches:
                    break

            results.append({
                "claim": claim,
                "similarity": (
                    matched_evidence[0]["similarity"]
                    if matched_evidence else 0.0
                ),
                "matched_evidence": matched_evidence
            })

        return results
