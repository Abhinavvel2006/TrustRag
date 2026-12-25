import re
import numpy as np

class CitationMatcher:

    def __init__(
        self,
        embedding_model,
        threshold=0.55,
        max_matches=3
    ):
        if not 0 <= threshold <= 1:
            raise ValueError(
                "Similarity threshold must be between 0 and 1."
            )

        if max_matches < 1:
            raise ValueError(
                "max_matches must be at least 1."
            )

        self.model = embedding_model
        self.threshold = threshold
        self.max_matches = max_matches

    def split_claims(self, answer):
        """
        Split generated answers into individual claims.

        Protect common abbreviations and decimal numbers
        from accidental sentence splitting.
        """

        if not isinstance(answer, str) or not answer.strip():
            return []

        text = answer.strip()

        # Protect common abbreviations.
        abbreviations = [
            "e.g.", "i.e.", "Dr.", "Mr.", "Mrs.",
            "Prof.", "Fig.", "Eq.", "vs.", "etc."
        ]

        for abbreviation in abbreviations:
            text = re.sub(
                re.escape(abbreviation),
                abbreviation.replace(".", "<DOT>"),
                text,
                flags=re.IGNORECASE
            )

        # Protect decimal numbers.
        text = re.sub(
            r"(?<=\d)\.(?=\d)",
            "<DOT>",
            text
        )

        # Split after sentence-ending punctuation.
        sentences = re.split(
            r'(?<=[.!?])\s+(?=[A-Z0-9\["])',
            text
        )

        claims = []

        for sentence in sentences:

            sentence = sentence.replace("<DOT>", ".").strip()

            if sentence:
                claims.append(sentence)

        return claims

    def match_claims(self, answer, evidence):
        """
        Match each generated claim against multiple
        evidence passages using cosine similarity.

        Returns the best evidence matches above the
        configured similarity threshold.

        Similarity is a relevance signal, not proof
        of factual entailment.
        """

        claims = self.split_claims(answer)

        if not claims or not evidence:
            return []

        # Remove empty or invalid evidence passages.
        valid_evidence = []

        for original_index, item in enumerate(evidence):

            if not isinstance(item, dict):
                continue

            text = item.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            valid_evidence.append({
                "original_index": original_index,
                "text": text.strip()
            })

        if not valid_evidence:
            return [
                {
                    "claim": claim,
                    "similarity": 0.0,
                    "matched_evidence": []
                }
                for claim in claims
            ]

        # Encode claims and evidence.
        claim_embeddings = self.model.encode(
            claims,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        evidence_texts = [
            item["text"]
            for item in valid_evidence
        ]

        evidence_embeddings = self.model.encode(
            evidence_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        claim_embeddings = np.asarray(
            claim_embeddings,
            dtype=np.float32
        )

        evidence_embeddings = np.asarray(
            evidence_embeddings,
            dtype=np.float32
        )

        # Validate embedding dimensions.
        if (
            claim_embeddings.ndim != 2
            or evidence_embeddings.ndim != 2
            or claim_embeddings.shape[1] != evidence_embeddings.shape[1]
        ):
            raise ValueError(
                "Claim and evidence embedding dimensions do not match."
            )

        # Cosine similarity because embeddings are normalized.
        similarities = np.matmul(
            claim_embeddings,
            evidence_embeddings.T
        )

        results = []

        for claim, scores in zip(claims, similarities):

            # Ignore invalid similarity values.
            scores = np.nan_to_num(
                scores,
                nan=-1.0,
                posinf=-1.0,
                neginf=-1.0
            )

            # Rank evidence by similarity.
            ranked_indices = np.argsort(
                scores
            )[::-1]

            matched_evidence = []

            for index in ranked_indices:

                score = float(scores[index])

                if score < self.threshold:
                    continue

                matched_evidence.append({
                    "evidence_index": valid_evidence[index][
                        "original_index"
                    ],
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
