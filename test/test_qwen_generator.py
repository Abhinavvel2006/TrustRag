from backend.generation.qwen_generator import QwenGenerator

generator = QwenGenerator()

evidence = [
    {
        "chunk_id": 1,
        "source": "sample_research.pdf",
        "page": 3,
        "text": (
            "Hybrid retrieval combines dense vector retrieval "
            "with sparse lexical retrieval. This approach helps "
            "retrieve relevant documents using semantic and "
            "keyword-based matching."
        )
    }
]

question = "What percentage improvement in accuracy does hybrid retrieval achieve?"

print("\nTesting TrustRAG Qwen Generator...\n")

result = generator.generate(question, evidence)

print("ANSWER:")
print(result["answer"])

print("\nCITATIONS:")
for citation in result["citations"]:
    print(citation)

print("\nEVIDENCE COUNT:", result["evidence_count"])
