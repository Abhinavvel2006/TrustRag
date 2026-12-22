import ollama

MODEL = "qwen2.5:3b"

try:
    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "Explain Retrieval-Augmented Generation in three technical points."
            }
        ]
    )

    print("Ollama connection successful!")
    print("\nQwen response:")
    print(response["message"]["content"])

except Exception as error:
    print("Ollama connection failed:", error)
