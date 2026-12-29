import os
import itertools
import numpy as np
import pandas as pd
from scipy.stats import binomtest

models = [
    "baseline_cnn",
    "resnet50",
    "convnext_tiny",
    "vit_base",
    "swin_tiny",
    "h_convnext_swin",
]

out_dir = "results/evaluation"

df = pd.read_csv("results/tables/multiclass_dedup_5fold.csv")
y_true = (
    df[df["orig_split"] == "test"]
    .reset_index(drop=True)["target"]
    .to_numpy()
)

predictions = {
    model: np.load(os.path.join(out_dir, f"preds_{model}.npy"))
    for model in models
}

rows = []

for model_a, model_b in itertools.combinations(models, 2):
    a_correct = predictions[model_a] == y_true
    b_correct = predictions[model_b] == y_true

    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    discordant = b + c

    p_value = (
        binomtest(min(b, c), discordant, 0.5).pvalue
        if discordant > 0 else 1.0
    )

    rows.append({
        "model_a": model_a,
        "model_b": model_b,
        "a_only_correct": b,
        "b_only_correct": c,
        "discordant_pairs": discordant,
        "p_value": p_value,
    })

# Holm correction for 15 pairwise comparisons
rows.sort(key=lambda x: x["p_value"])
m = len(rows)
running_max = 0.0

for i, row in enumerate(rows):
    adjusted = min(1.0, (m - i) * row["p_value"])
    running_max = max(running_max, adjusted)
    row["holm_adjusted_p"] = running_max
    row["significant_0.05"] = running_max < 0.05

results = pd.DataFrame(rows)
results.to_csv(
    os.path.join(out_dir, "mcnemar_pairwise.csv"),
    index=False
)

print("\nPAIRWISE McNEMAR TEST WITH HOLM CORRECTION")
print(results.to_string(index=False))
print("\nSaved: results/evaluation/mcnemar_pairwise.csv")
