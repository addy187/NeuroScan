
import os
import json
import time
import random
import argparse

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from src.dataset_builder import BrainMRIDataset, BraTS228kSliceDataset
from src.preprocessing import get_transforms
from src.models import build_model, count_parameters_millions
from src.losses import build_criterion


# --------------------------------------------------
# DEVICE CONFIGURATION
# --------------------------------------------------

def get_device():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\n[Device] Using: {device}")

    if device.type == "mps":
        print("[Device] Apple Silicon GPU acceleration enabled.")
    elif device.type == "cuda":
        print(f"[Device] NVIDIA GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[Device] Running on CPU.")

    return device


# --------------------------------------------------
# REPRODUCIBILITY
# --------------------------------------------------

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


# --------------------------------------------------
# MIXUP
# --------------------------------------------------

def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0

    idx = torch.randperm(x.size(0), device=x.device)

    mixed_x = lam * x + (1.0 - lam) * x[idx]

    return mixed_x, y, y[idx], lam


# --------------------------------------------------
# TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp=True,
    use_mixup=True
):
    model.train()

    running_loss = 0.0
    preds_all = []
    targets_all = []

    use_amp = use_amp and device.type == "cuda"

    for x, y in tqdm(loader, leave=False, desc="Train"):

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=use_amp
        ):
            if use_mixup and random.random() < 0.5:

                xm, ya, yb, lam = mixup_data(
                    x, y, alpha=0.2
                )

                logits = model(xm)

                loss = (
                    lam * criterion(logits, ya)
                    + (1.0 - lam) * criterion(logits, yb)
                )

            else:
                logits = model(x)
                loss = criterion(logits, y)

        scaler.scale(loss).backward()

        if scaler.is_enabled():
            scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * x.size(0)

        preds_all.extend(
            logits.argmax(dim=1).detach().cpu().numpy()
        )

        targets_all.extend(
            y.detach().cpu().numpy()
        )

    n = len(loader.dataset)

    return (
        running_loss / n,
        accuracy_score(targets_all, preds_all),
        f1_score(
            targets_all,
            preds_all,
            average="macro",
            zero_division=0
        )
    )


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device,
    use_amp=True
):
    model.eval()

    running_loss = 0.0
    preds_all = []
    targets_all = []

    use_amp = use_amp and device.type == "cuda"

    for x, y in tqdm(loader, leave=False, desc="Validation"):

        x = x.to(device)
        y = y.to(device)

        with torch.amp.autocast(
            device_type="cuda",
            enabled=use_amp
        ):
            logits = model(x)
            loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)

        preds_all.extend(
            logits.argmax(dim=1).cpu().numpy()
        )

        targets_all.extend(
            y.cpu().numpy()
        )

    n = len(loader.dataset)

    return (
        running_loss / n,
        accuracy_score(targets_all, preds_all),
        f1_score(
            targets_all,
            preds_all,
            average="macro",
            zero_division=0
        )
    )


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def run_training(
    manifest_csv: str,
    model_name: str,
    out_dir: str,
    fold: int = 0,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 1e-4,
    loss_name: str = "label_smoothed_ce",
    fusion: str = "gated",
    use_crop: bool = True,
    use_clahe: bool = True,
    use_mixup: bool = True,
    brats_mode: bool = False,
    seed: int = 42,
    num_workers: int = 0,
):

    seed_everything(seed)

    device = get_device()

    df = pd.read_csv(manifest_csv)

    if brats_mode:

        train_df = df[
            df["split"] == "train"
        ].reset_index(drop=True)

        val_df = df[
            df["split"] == "val"
        ].reset_index(drop=True)

        num_classes = 2

        train_ds = BraTS228kSliceDataset(
            train_df,
            transform=get_transforms(224, is_train=True)
        )

        val_ds = BraTS228kSliceDataset(
            val_df,
            transform=get_transforms(224, is_train=False)
        )

    else:

        # Only official Training images participate in cross-validation.
        official_train_df = df[
            df["orig_split"] == "train"
        ].copy()

        train_df = official_train_df[
            official_train_df["fold"] != fold
        ].reset_index(drop=True)

        val_df = official_train_df[
            official_train_df["fold"] == fold
        ].reset_index(drop=True)

        num_classes = 4

        train_ds = BrainMRIDataset(
            train_df,
            transform=get_transforms(224, True),
            use_crop=use_crop,
            use_clahe=use_clahe
        )

        val_ds = BrainMRIDataset(
            val_df,
            transform=get_transforms(224, False),
            use_crop=use_crop,
            use_clahe=use_clahe
        )

    print(f"\nTraining samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    # BUILD MODEL

    model = build_model(
        model_name,
        num_classes=num_classes,
        pretrained=True,
        fusion=fusion
    ).to(device)

    print(
        f"\nModel parameters: "
        f"{count_parameters_millions(model):.2f}M"
    )

    criterion = build_criterion(
        loss_name=loss_name,
        label_smoothing=0.1
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=1e-6
    )

    # AMP only for NVIDIA CUDA

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    os.makedirs(out_dir, exist_ok=True)

    best_f1 = -1.0
    patience_cnt = 0
    history = []

    t0 = time.time()

    # --------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------

    for ep in range(1, epochs + 1):

        epoch_start = time.time()

        tr_loss, tr_acc, tr_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp=True,
            use_mixup=use_mixup
        )

        va_loss, va_acc, va_f1 = validate(
            model,
            val_loader,
            criterion,
            device,
            use_amp=True
        )

        scheduler.step()

        epoch_time = time.time() - epoch_start

        history.append({
            "epoch": ep,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "train_f1": tr_f1,
            "val_loss": va_loss,
            "val_acc": va_acc,
            "val_f1": va_f1,
            "epoch_seconds": round(epoch_time, 2)
        })

        print(
            f"\n[{model_name} | Epoch {ep:02d}/{epochs}] "
            f"Train Loss={tr_loss:.4f} "
            f"Train Acc={tr_acc:.4f} "
            f"Train F1={tr_f1:.4f} | "
            f"Val Loss={va_loss:.4f} "
            f"Val Acc={va_acc:.4f} "
            f"Val F1={va_f1:.4f} | "
            f"Time={epoch_time:.1f}s"
        )

        # SAVE BEST MODEL

        if va_f1 > best_f1:

            best_f1 = va_f1
            patience_cnt = 0

            checkpoint_path = os.path.join(
                out_dir,
                f"{model_name}_fold{fold}_best.pt"
            )

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print(f"[Checkpoint] Saved: {checkpoint_path}")

        else:

            patience_cnt += 1

            if patience_cnt >= 6:

                print(
                    f"[EarlyStopping] Triggered at epoch {ep}"
                )

                break

    # --------------------------------------------------
    # SAVE TRAINING SUMMARY
    # --------------------------------------------------

    elapsed_min = (time.time() - t0) / 60.0

    summary = {
        "model": model_name,
        "fold": fold,
        "device": str(device),
        "params_m": round(
            count_parameters_millions(model), 2
        ),
        "best_val_f1": round(best_f1, 4),
        "train_minutes": round(elapsed_min, 2),
        "history": history
    }

    history_path = os.path.join(
        out_dir,
        f"{model_name}_fold{fold}_history.json"
    )

    with open(history_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nTraining completed!")
    print(f"Best validation F1: {best_f1:.4f}")
    print(f"Total training time: {elapsed_min:.2f} minutes")

    return summary


# --------------------------------------------------
# COMMAND LINE INTERFACE
# --------------------------------------------------

if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument("--manifest", required=True)
    p.add_argument("--model", required=True)

    p.add_argument(
        "--out_dir",
        default="results/checkpoints"
    )

    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)

    p.add_argument(
        "--loss",
        default="label_smoothed_ce"
    )

    p.add_argument(
        "--fusion",
        default="gated"
    )

    p.add_argument(
        "--brats_mode",
        action="store_true"
    )

    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()

    run_training(
        manifest_csv=args.manifest,
        model_name=args.model,
        out_dir=args.out_dir,
        fold=args.fold,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_name=args.loss,
        fusion=args.fusion,
        brats_mode=args.brats_mode,
        num_workers=args.num_workers,
        seed=args.seed
    )
