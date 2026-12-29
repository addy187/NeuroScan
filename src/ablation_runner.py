import os
import pandas as pd
from src.train import run_training
from src.evaluate import evaluate_checkpoint


def run_all_ablations(manifest_csv: str, out_root: str = "results/ablations", epochs: int = 12):
    """
    Execute 4 publication-grade ablation studies automatically:
      1. Preprocessing ablation (Raw vs. Crop+CLAHE)
      2. Loss ablation (Standard CE vs. Label-Smoothed CE vs. Focal Loss)
      3. Hybrid fusion ablation (Concat vs. Weighted vs. Gated Attention)
      4. Inference ablation (No TTA vs. 5-View TTA)
    """
    df = pd.read_csv(manifest_csv)
    test_df = df[df["fold"] == 0].reset_index(drop=True)
    rows = []

    experiments = [
        ("A1_Raw_NoPreproc", "h_convnext_swin", "label_smoothed_ce", "gated", False, False, False),
        ("A1_Crop_CLAHE",    "h_convnext_swin", "label_smoothed_ce", "gated", True,  True,  False),
        ("A2_Loss_CE",       "h_convnext_swin", "ce",                "gated", True,  True,  False),
        ("A2_Loss_Focal",    "h_convnext_swin", "focal",             "gated", True,  True,  False),
        ("A3_Fusion_Concat", "h_convnext_swin", "label_smoothed_ce", "concat", True, True,  False),
        ("A3_Fusion_Weight", "h_convnext_swin", "label_smoothed_ce", "weighted", True, True, False),
        ("A4_Full_Gated_TTA","h_convnext_swin", "label_smoothed_ce", "gated", True,  True,  True),
    ]

    for exp_name, model_name, loss_name, fusion, crop, clahe, tta in experiments:
        exp_dir = os.path.join(out_root, exp_name)
        run_training(
            manifest_csv=manifest_csv, model_name=model_name, out_dir=exp_dir,
            fold=0, epochs=epochs, loss_name=loss_name, fusion=fusion,
            use_crop=crop, use_clahe=clahe
        )
        ckpt = os.path.join(exp_dir, f"{model_name}_fold0_best.pt")
        m = evaluate_checkpoint(model_name, ckpt, test_df, out_dir=exp_dir, use_tta=tta, fusion=fusion)
        m["experiment"] = exp_name
        rows.append(m)

    res_df = pd.DataFrame(rows)
    os.makedirs("results/tables", exist_ok=True)
    res_df.to_csv("results/tables/ablation_summary.csv", index=False)
    res_df.to_latex("results/tables/ablation_summary.tex", index=False)
    print("[Ablations] Saved CSV & LaTeX tables in results/tables/")
    return res_df
