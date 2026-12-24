from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "manual_answer_evaluation_corrected.csv"
OUTPUT_DIR = BASE_DIR / "evaluation_results"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load evaluation data
df = pd.read_csv(CSV_FILE)

# Exclude rows with missing scores
score_columns = [
    "base_correctness",
    "base_faithfulness",
    "base_completeness",
    "fine_correctness",
    "fine_faithfulness",
    "fine_completeness"
]

# Convert scores to numeric
for column in score_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Calculate model averages
metrics = ["correctness", "faithfulness", "completeness"]

results = {}

for model, prefix in [
    ("Base Model", "base"),
    ("Fine-tuned Model", "fine")
]:
    results[model] = {}

    for metric in metrics:
        column = f"{prefix}_{metric}"
        results[model][metric] = df[column].mean()

    results[model]["overall"] = (
        sum(results[model][metric] for metric in metrics) / 3
    )

# Display results
print("\n========== TRUST RAG EVALUATION ==========")

for model, scores in results.items():
    print(f"\n{model}")

    for metric, score in scores.items():
        print(f"{metric.title()}: {score:.3f} / 2")

    print(
        f"Normalized Score: "
        f"{scores['overall'] / 2 * 100:.2f}%"
    )

# Save summary
summary = pd.DataFrame(results).T
summary.to_csv(OUTPUT_DIR / "model_comparison.csv")

# Save question-level results
df.to_csv(
    OUTPUT_DIR / "question_level_evaluation.csv",
    index=False
)

# Plot metric comparison
plot_data = pd.DataFrame(
    {
        "Base Model": [
            results["Base Model"][metric] for metric in metrics
        ],
        "Fine-tuned Model": [
            results["Fine-tuned Model"][metric] for metric in metrics
        ]
    },
    index=metrics
)

plot_data.plot(kind="bar", figsize=(9, 5))
plt.title("TrustRAG: Base vs Fine-tuned Model")
plt.ylabel("Average Score (0–2)")
plt.ylim(0, 2)
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_comparison.png",
    dpi=300
)

plt.show()

print("\nEvaluation completed.")
print(f"Results saved to: {OUTPUT_DIR}")
