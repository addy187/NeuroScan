import os
import json
import time
import gc

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    cohen_kappa_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve,
)

from src.models import build_model, count_parameters_millions
from src.dataset_builder import BrainMRIDataset, IDX_TO_CLASS
from src.preprocessing import get_transforms


MODELS = [
    "baseline_cnn",
    "resnet50",
    "convnext_tiny",
    "vit_base",
    "swin_tiny",
    "h_convnext_swin",
]


def get_device():
    if torch.backends.mps.is_available():
        print("[Device] Using Apple MPS")
        return torch.device("mps")
    if torch.cuda.is_available():
        print("[Device] Using CUDA")
        return torch.device("cuda")
    print("[Device] Using CPU")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits_all = []
    targets_all = []

    if device.type == "mps":
        torch.mps.synchronize()

    start = time.time()

    for images, targets in loader:
        images = images.to(device)
        logits = model(images)

        logits_all.append(logits.cpu())
        targets_all.append(targets.cpu())

    if device.type == "mps":
        torch.mps.synchronize()

    elapsed = time.time() - start

    logits_all = torch.cat(logits_all).numpy()
    targets_all = torch.cat(targets_all).numpy()

    latency = elapsed * 1000 / len(targets_all)

    return logits_all, targets_all, latency


def evaluate_one_model(model_name, test_df, device, out_dir):
    ckpt_path = os.path.join(
        "results/final_benchmark",
        f"{model_name}_fold0_best.pt"
    )

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print(f"\n{'=' * 60}")
    print(f"Evaluating: {model_name}")
    print(f"{'=' * 60}")

    dataset = BrainMRIDataset(
        test_df,
        transform=get_transforms(224, is_train=False),
        use_crop=True,
        use_clahe=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = build_model(
        model_name,
        num_classes=4,
        pretrained=False,
        fusion="gated",
    ).to(device)

    state_dict = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict, strict=True)

    logits, targets, latency = predict(model, loader, device)

    # Standard softmax inference: no test-set temperature fitting or TTA.
    shifted_logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(shifted_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    preds = probs.argmax(axis=1)

    targets_oh = np.eye(4)[targets]

    metrics = {
        "model": model_name,
        "params_m": round(count_parameters_millions(model), 2),
        "test_images": int(len(targets)),
        "accuracy": round(accuracy_score(targets, preds) * 100, 2),
        "macro_precision": round(
            precision_score(targets, preds, average="macro", zero_division=0) * 100, 2
        ),
        "macro_recall": round(
            recall_score(targets, preds, average="macro", zero_division=0) * 100, 2
        ),
        "macro_f1": round(
            f1_score(targets, preds, average="macro", zero_division=0) * 100, 2
        ),
        "weighted_f1": round(
            f1_score(targets, preds, average="weighted", zero_division=0) * 100, 2
        ),
        "roc_auc_ovr": round(
            roc_auc_score(targets_oh, probs, multi_class="ovr") * 100, 2
        ),
        "pr_auc_macro": round(
            average_precision_score(targets_oh, probs, average="macro") * 100, 2
        ),
        "cohen_kappa": round(cohen_kappa_score(targets, preds), 4),
        "mcc": round(matthews_corrcoef(targets, preds), 4),
        "latency_ms_per_img": round(latency, 2),
    }

    class_names = [IDX_TO_CLASS[i].capitalize() for i in range(4)]

    # Confusion matrix
    cm = confusion_matrix(targets, preds, labels=list(range(4)))

    plt.figure(figsize=(7, 6), dpi=200)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"cm_{model_name}.png"))
    plt.close()

    # ROC curves
    plt.figure(figsize=(7, 6), dpi=200)

    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(targets_oh[:, i], probs[:, i])
        auc_value = roc_auc_score(targets_oh[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"{class_name} (AUC={auc_value:.3f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"roc_{model_name}.png"))
    plt.close()

    # Save predictions and probabilities
    np.save(os.path.join(out_dir, f"preds_{model_name}.npy"), preds)
    np.save(os.path.join(out_dir, f"probs_{model_name}.npy"), probs)

    # Save per-class classification report
    report = classification_report(
        targets,
        preds,
        labels=list(range(4)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    with open(os.path.join(out_dir, f"report_{model_name}.json"), "w") as f:
        json.dump(report, f, indent=2)

    del model, loader, dataset, state_dict
    gc.collect()

    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"[Result] Accuracy: {metrics['accuracy']}%")
    print(f"[Result] Macro F1: {metrics['macro_f1']}%")
    print(f"[Result] Latency: {metrics['latency_ms_per_img']} ms/image")

    return metrics


def main():
    manifest_path = "results/tables/multiclass_dedup_5fold.csv"
    out_dir = "results/evaluation"

    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_csv(manifest_path)

    test_df = df[df["orig_split"] == "test"].copy()
    test_df = test_df.reset_index(drop=True)

    if len(test_df) == 0:
        raise ValueError("No independent test samples found.")

    if test_df["target"].isna().any():
        raise ValueError("Missing target labels in test split.")

    print(f"Independent test samples: {len(test_df)}")
    print("\nTest class distribution:")
    print(test_df["label"].value_counts())

    device = get_device()
    all_results = []

    for model_name in MODELS:
        metrics = evaluate_one_model(
            model_name=model_name,
            test_df=test_df,
            device=device,
            out_dir=out_dir,
        )
        all_results.append(metrics)

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(
        "macro_f1", ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        os.path.join(out_dir, "test_metrics.csv"),
        index=False,
    )

    with open(os.path.join(out_dir, "test_metrics.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 70)
    print("FINAL INDEPENDENT TEST RESULTS")
    print("=" * 70)
    print(results_df.to_string(index=False))
    print(f"\nResults saved in: {out_dir}")


if __name__ == "__main__":
    main()
