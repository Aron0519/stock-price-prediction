import pandas as pd
import matplotlib.pyplot as plt
import os

# Load experimental results
results = pd.read_csv("multi_stock_results.csv")
average = pd.read_csv("average_results.csv")

# Create a folder for the graphs
os.makedirs("graphs", exist_ok=True)

# ---------------------------------------
# Graph 1: Accuracy comparison by stock
# ---------------------------------------

accuracy = results.pivot(
    index="Stock",
    columns="Model",
    values="Accuracy"
)

accuracy = accuracy[
    ["Baseline", "Proposed", "Always-UP"]
] * 100

accuracy.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#64748b", "#2563eb", "#f59e0b"]
)

plt.title("Stock Prediction Accuracy Comparison")
plt.xlabel("Stock")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=0)
plt.legend(title="Model")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/accuracy_comparison.png",
    dpi=300
)

plt.close()

# ---------------------------------------
# Graph 2: Average performance metrics
# ---------------------------------------

metrics = average.set_index("Model")

metrics = metrics.loc[
    ["Baseline", "Proposed", "Always-UP"]
]

metrics = metrics[
    ["Accuracy", "Precision", "Recall", "F1-score"]
] * 100

metrics.T.plot(
    kind="bar",
    figsize=(10, 6),
    color=["#64748b", "#2563eb", "#f59e0b"]
)

plt.title("Average Model Performance Across Five Stocks")
plt.xlabel("Performance Metric")
plt.ylabel("Score (%)")
plt.ylim(0, 110)
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/average_performance.png",
    dpi=300
)

plt.close()

# ---------------------------------------
# Graph 3: Improvement from indicators
# ---------------------------------------

improvement = (
    accuracy["Proposed"] - accuracy["Baseline"]
)

colors = [
    "green" if value >= 0 else "red"
    for value in improvement
]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    improvement.index,
    improvement.values,
    color=colors
)

plt.bar_label(bars, fmt="%.2f", padding=3)

plt.axhline(0, color="black", linewidth=1)

plt.title("Impact of Adding Technical Indicators")
plt.xlabel("Stock")
plt.ylabel("Accuracy Improvement (Percentage Points)")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/indicator_improvement.png",
    dpi=300
)

plt.close()

print("All research graphs generated successfully!")
print("Check the graphs folder.")
