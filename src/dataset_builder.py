import os
import re
import glob
import h5py
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, GroupShuffleSplit
import torch
from torch.utils.data import Dataset
import cv2

from src.preprocessing import preprocess_mri_image

CLASS_TO_IDX = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


def normalize_label(folder_name: str) -> str:
    """Harmonize folder names across Kaggle / Figshare / SARTAJ datasets."""
    s = folder_name.lower().replace("_", "").replace("-", "").replace(" ", "")
    if "glioma" in s:
        return "glioma"
    if "meningioma" in s:
        return "meningioma"
    if "pituitary" in s:
        return "pituitary"
    if "notumor" in s or "normal" in s or "healthy" in s or "no" == s:
        return "notumor"
    raise ValueError(f"Unrecognized class folder: {folder_name}")





def build_deduplicated_multiclass_csv(
    data_root: str,
    out_csv: str,
    phash_threshold: int = 4,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Deduplicate within the same class.
    Prioritize official Testing images so Training duplicates
    are removed instead of independent Testing samples.
    Create CV folds using Training images only.
    """
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")
    image_paths = []

    for ext in exts:
        image_paths.extend(
            glob.glob(os.path.join(data_root, "**", ext), recursive=True)
        )

    def get_split(path):
        parts = {p.lower() for p in Path(path).parts}
        if "testing" in parts or "test" in parts:
            return "test"
        if "training" in parts or "train" in parts:
            return "train"
        return None

    # Testing images are processed first.
    image_paths = sorted(
        image_paths,
        key=lambda p: (0 if get_split(p) == "test" else 1, p)
    )

    print(f"[DataBuilder] Found {len(image_paths)} raw images.")

    records = []
    seen_hashes = {}  # label -> list of retained hashes
    duplicates_removed = 0

    for path in tqdm(image_paths, desc="Deduplicating via pHash"):
        split = get_split(path)

        if split is None:
            continue

        try:
            label = normalize_label(Path(path).parent.name)

            with Image.open(path) as img:
                phash = imagehash.phash(img.convert("L"))

        except Exception as exc:
            print(f"[Warning] Skipping {path}: {exc}")
            continue

        # Compare only images belonging to the same class.
        class_hashes = seen_hashes.setdefault(label, [])

        is_duplicate = any(
            (phash - existing_hash) <= phash_threshold
            for existing_hash in class_hashes
        )

        if is_duplicate:
            duplicates_removed += 1
            continue

        class_hashes.append(phash)

        records.append({
            "filepath": os.path.abspath(path),
            "label": label,
            "target": CLASS_TO_IDX[label],
            "orig_split": split,
            "phash": str(phash),
        })

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No valid MRI images found.")

    # Only official Training images receive CV folds.
    df["fold"] = -1

    train_df = df[df["orig_split"] == "train"]

    if train_df.empty:
        raise ValueError("No official Training images found.")

    if train_df["target"].value_counts().min() < n_folds:
        raise ValueError("Insufficient images in a class for requested folds.")

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed
    )

    for fold, (_, val_positions) in enumerate(
        skf.split(train_df, train_df["target"])
    ):
        df.loc[train_df.index[val_positions], "fold"] = fold

    output_dir = os.path.dirname(out_csv)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df.to_csv(out_csv, index=False)

    print(f"\nRaw images: {len(image_paths)}")
    print(f"Unique images: {len(df)}")
    print(f"Duplicates removed: {duplicates_removed}")

    print("\nSplit × class:")
    print(pd.crosstab(df["orig_split"], df["label"]))

    print("\nFold distribution:")
    print(df[df["orig_split"] == "train"]["fold"].value_counts().sort_index())

    print(f"\nManifest saved: {out_csv}")

    return df


def index_brats2020_228k_slices(
    h5_dir: str,
    out_csv: str,
    min_brain_ratio: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Index BraTS 2020 HDF5 slices (57,195 multi-modal slices x 4 modalities = 228,780 2D images)
    on-the-fly without duplicating 50GB+ of PNGs on disk, and enforce strict PATIENT-LEVEL splits
    using `volume_no` so zero slices from the same patient cross train/val/test.
    """
    h5_files = sorted(glob.glob(os.path.join(h5_dir, "**", "*.h5"), recursive=True))
    print(f"[BraTS-228k] Found {len(h5_files)} HDF5 slice files in {h5_dir}")

    rows = []
    pattern = re.compile(r"volume_(\d+)_slice_(\d+)")

    for fpath in tqdm(h5_files, desc="Indexing BraTS 2020 228k modalities"):
        m = pattern.search(os.path.basename(fpath))
        if not m:
            continue
        vol_id, slice_id = int(m.group(1)), int(m.group(2))

        try:
            with h5py.File(fpath, "r") as hf:
                img = hf["image"][:]     # shape (240, 240, 4): T1, T1ce, T2, FLAIR
                mask = hf["mask"][:]     # shape (240, 240, 3): tumor sub-regions
        except Exception:
            continue

        brain_ratio = float((img.sum(axis=-1) > 0).mean())
        if brain_ratio < min_brain_ratio:
            continue

        has_tumor = int(mask.sum() > 0)
        for mod_idx, mod_name in enumerate(["t1", "t1ce", "t2", "flair"]):
            rows.append({
                "h5_path": os.path.abspath(fpath),
                "volume_id": vol_id,
                "slice_id": slice_id,
                "modality_idx": mod_idx,
                "modality": mod_name,
                "target": has_tumor,  # 1 = Glioma tumor present, 0 = Healthy slice
            })

    df = pd.DataFrame(rows)
    # Strict Patient-Level Split (80% train / 10% val / 10% test)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, temp_idx = next(gss1.split(df, df["target"], groups=df["volume_id"]))
    temp_df = df.iloc[temp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(gss2.split(temp_df, temp_df["target"], groups=temp_df["volume_id"]))

    df["split"] = "train"
    df.iloc[temp_idx[val_rel], df.columns.get_loc("split")] = "val"
    df.iloc[temp_idx[test_rel], df.columns.get_loc("split")] = "test"

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[BraTS-228k] Indexed {len(df):,} non-empty 2D MRI modality slices across "
          f"{df['volume_id'].nunique()} patients -> {out_csv}")
    return df


class BrainMRIDataset(Dataset):
    """PyTorch Dataset for 4-class RGB MRI classification with optional preprocessing."""
    def __init__(self, df: pd.DataFrame, transform=None, use_crop: bool = True, use_clahe: bool = True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.use_crop = use_crop
        self.use_clahe = use_clahe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(row["filepath"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = preprocess_mri_image(img, use_crop=self.use_crop, use_clahe=self.use_clahe)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, torch.tensor(int(row["target"]), dtype=torch.long)


class BraTS228kSliceDataset(Dataset):
    """On-the-fly HDF5 Dataset for large-scale 100k-228k BraTS 2020 2D slice training."""
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with h5py.File(row["h5_path"], "r") as hf:
            sl = hf["image"][:, :, int(row["modality_idx"])]
        sl_min, sl_max = sl.min(), sl.max()
        if sl_max > sl_min:
            sl = ((sl - sl_min) / (sl_max - sl_min) * 255.0).astype(np.uint8)
        else:
            sl = np.zeros_like(sl, dtype=np.uint8)
        img = cv2.cvtColor(sl, cv2.COLOR_GRAY2RGB)
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img, torch.tensor(int(row["target"]), dtype=torch.long)
