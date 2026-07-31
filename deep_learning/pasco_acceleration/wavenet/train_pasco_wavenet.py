#!/usr/bin/env python
from __future__ import annotations

import contextlib
import json
import math
import os
import random
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

DATASET_NAME = "pasco_acceleration"
MODEL_NAME = "wavenet"
KAGGLE_DATASET_SUBDIR = "Processed"
REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_DATASET_ROOT = REPO_ROOT / "datasets" / "pasco_acceleration"
KAGGLE_HISTORY_DIR = str(Path(os.environ.get("TRAIN_HISTORY_DIR", Path(__file__).resolve().parent))) if "__file__" in globals() else "/kaggle/working/History"
KAGGLE_WORKING_DATASET_ROOT = str(Path(os.environ.get("PASCO_ACCELERATION_DATASET_ROOT", LOCAL_DATASET_ROOT)))
KAGGLE_INPUT_ROOT_CANDIDATES = [
    str(LOCAL_DATASET_ROOT),
    "/kaggle/input/datasets/tritrn66/datapasco2",
    "/kaggle/input/datasets/trtrnthanh/datapasco2",
]
EXPECTED_CHANNELS = 3
END_T = None
CONVERT_OVERWRITE = False
ACC_COLUMNS = [
    "Acceleration - x, 964-462 (m/s?) Run 1",
    "Acceleration - x, 966-489 (m/s?) Run 1",
    "Acceleration - x, 969-321 (m/s?) Run 1",
]
SOURCE_SUBDIR_CANDIDATES = [".", "Processed"]
CSV_SEP_CANDIDATES = [",", ";", None]


def normalize_col_name(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def class_dirs(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(path for path in base.iterdir() if path.is_dir())


def find_source_dir_for_class(class_dir: Path, subdir_candidates: list[str]) -> Optional[Path]:
    for subdir in subdir_candidates:
        candidate = class_dir if subdir == "." else class_dir / subdir
        if candidate.is_dir() and any(path.suffix.lower() == ".csv" for path in candidate.iterdir() if path.is_file()):
            return candidate
    return None


def detect_npy_dataset_root(candidates: list[str], subdir: str) -> str:
    subdir_path = Path(subdir)
    for candidate in candidates:
        root = Path(candidate)
        dirs = class_dirs(root)
        if dirs and any((class_dir / subdir_path).is_dir() and any((class_dir / subdir_path).glob("*.npy")) for class_dir in dirs):
            return str(root)
    raise FileNotFoundError("Cannot find dataset root containing .npy files.")


def detect_source_root(candidates: list[str], subdir_candidates: list[str]) -> str:
    for candidate in candidates:
        root = Path(candidate)
        dirs = class_dirs(root)
        if dirs and any(find_source_dir_for_class(class_dir, subdir_candidates) is not None for class_dir in dirs):
            return str(root)
    raise FileNotFoundError("Cannot find dataset root containing .csv files.")


def read_csv_flexible(file_path: Path) -> pd.DataFrame:
    last_error = None
    for sep in CSV_SEP_CANDIDATES:
        try:
            if sep is None:
                frame = pd.read_csv(file_path, sep=None, engine="python")
            else:
                frame = pd.read_csv(file_path, sep=sep)
            if frame.shape[1] > 1:
                return frame
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Failed to read CSV {file_path}: {last_error}")


def select_acc_columns(frame: pd.DataFrame, explicit_cols: list[str], expected_channels: int) -> list[str]:
    normalized = {normalize_col_name(col): col for col in frame.columns}
    picked = [normalized[normalize_col_name(col)] for col in explicit_cols if normalize_col_name(col) in normalized]
    if len(picked) == expected_channels:
        return picked
    fallback = [col for col in frame.columns if "acceleration - x" in normalize_col_name(col) and "run 1" in normalize_col_name(col)]
    if len(fallback) < expected_channels:
        raise ValueError(f"Expected at least {expected_channels} acceleration-x columns, found {len(fallback)}. Columns={list(frame.columns)}")
    return fallback[:expected_channels]


def load_source_array(file_path: Path) -> np.ndarray:
    frame = read_csv_flexible(file_path)
    cols = select_acc_columns(frame, ACC_COLUMNS, EXPECTED_CHANNELS)
    numeric = frame.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    array = numeric.to_numpy(dtype=np.float32)
    if array.ndim != 2 or int(array.shape[1]) != EXPECTED_CHANNELS:
        raise ValueError(f"Invalid array shape from {file_path}: {array.shape}")
    if not np.all(np.isfinite(array)):
        bad_rows = np.where(np.any(~np.isfinite(array), axis=1))[0]
        if bad_rows.size:
            first_bad = int(bad_rows[0])
            trailing_bad = np.arange(first_bad, array.shape[0])
            if np.array_equal(bad_rows, trailing_bad):
                trimmed = array[:first_bad, :]
                if trimmed.shape[0] > 0:
                    print(f"[TRIM] {file_path}: trimmed trailing bad rows from index {first_bad} to {array.shape[0] - 1}")
                    return np.asarray(trimmed, dtype=np.float32)
        raise ValueError(f"Non-finite values detected in selected columns of {file_path}")
    return array


def convert_source_to_npy(input_root: str, output_root: str, output_subdir: str, channels: int, end_t: Optional[int], overwrite: bool) -> dict:
    in_root = Path(input_root)
    out_root = Path(output_root)
    converted = 0
    skipped = 0
    errors = 0
    for class_dir in class_dirs(in_root):
        src_dir = find_source_dir_for_class(class_dir, SOURCE_SUBDIR_CANDIDATES)
        if src_dir is None:
            continue
        out_dir = out_root / class_dir.name / output_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        for source_path in tqdm(sorted(path for path in src_dir.iterdir() if path.is_file() and path.suffix.lower() == ".csv"), desc=f"class {class_dir.name}", leave=False):
            npy_path = out_dir / f"{source_path.stem}.npy"
            if npy_path.exists() and not overwrite:
                skipped += 1
                continue
            try:
                array = load_source_array(source_path)
                np.save(npy_path, np.asarray(array if end_t is None else array[: int(end_t), :], dtype=np.float32))
                converted += 1
            except Exception as exc:
                errors += 1
                print(f"[ERROR] {source_path}: {exc}")
    return {"converted": converted, "skipped": skipped, "errors": errors}


def prepare_dataset_root() -> str:
    candidates = [KAGGLE_WORKING_DATASET_ROOT] + KAGGLE_INPUT_ROOT_CANDIDATES
    try:
        dataset_root = detect_npy_dataset_root(candidates, KAGGLE_DATASET_SUBDIR)
        print(f"Using existing npy dataset: {dataset_root}")
        return dataset_root
    except FileNotFoundError:
        source_root = detect_source_root(candidates, SOURCE_SUBDIR_CANDIDATES)
        print(f"Found raw source dataset: {source_root}")
        summary = convert_source_to_npy(source_root, KAGGLE_WORKING_DATASET_ROOT, KAGGLE_DATASET_SUBDIR, EXPECTED_CHANNELS, END_T, CONVERT_OVERWRITE)
        print("Conversion summary:", summary)
        dataset_root = detect_npy_dataset_root([KAGGLE_WORKING_DATASET_ROOT], KAGGLE_DATASET_SUBDIR)
        print(f"Converted dataset ready at: {dataset_root}")
        return dataset_root

def set_global_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)



def make_autocast(use_amp: bool, device_type: str):
    if not use_amp:
        return contextlib.nullcontext()
    try:
        from torch.amp import autocast as amp_autocast
        return amp_autocast(device_type=device_type, enabled=True)
    except Exception:
        from torch.cuda.amp import autocast as cuda_autocast
        return cuda_autocast(enabled=True)


def make_scaler(use_amp: bool, device_type: str):
    if not use_amp:
        return None
    try:
        from torch.amp import GradScaler as amp_grad_scaler
        try:
            return amp_grad_scaler(device_type=device_type, enabled=True)
        except TypeError:
            return amp_grad_scaler(enabled=True)
    except Exception:
        from torch.cuda.amp import GradScaler as cuda_grad_scaler
        return cuda_grad_scaler(enabled=True)


def plot_performance(history: dict, save_base: str, title: str) -> None:
    xs = np.arange(1, len(history["loss"]) + 1)
    plt.rcParams.update({
        "font.size": 16,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 15,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=200)
    ax1.plot(xs, np.asarray(history["acc"]) * 100.0, color="red", label="acc")
    ax1.plot(xs, np.asarray(history["val_acc"]) * 100.0, color="blue", label="val_acc")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title(title)
    ax1.grid(axis="x", color="0.85")
    ax1.grid(axis="y", color="0.85")
    ax1.legend(loc="best")
    ax2.plot(xs, history["loss"], color="red", label="loss")
    ax2.plot(xs, history["val_loss"], color="blue", label="val_loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(axis="x", color="0.85")
    ax2.grid(axis="y", color="0.85")
    ax2.legend(loc="best")
    fig.tight_layout(pad=0.8)
    fig.savefig(save_base + ".png", dpi=500, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_probs: np.ndarray, save_base: str, title: str) -> None:
    del title
    cm = confusion_matrix(y_true, np.argmax(y_probs, axis=1))
    classes = [str(i) for i in range(cm.shape[0])]

    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
    })

    fig, ax = plt.subplots(figsize=(10, 9), dpi=200)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")

    ax.set_title("")
    ax.set_xlabel("Predicted label", fontsize=24, labelpad=12)
    ax.set_ylabel("True label", fontsize=24, labelpad=12)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("bottom")
    ax.tick_params(axis="x", labelrotation=0, pad=8)
    ax.tick_params(axis="y", pad=8)

    for text in ax.texts:
        text.set_fontsize(20)

    fig.tight_layout(pad=0.6)
    fig.savefig(save_base + ".png", dpi=500, bbox_inches="tight")
    plt.close(fig)


def build_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion": confusion_matrix(y_true, y_pred).tolist(),
    }


def starts_for_length(length: int, window: int) -> list[int]:
    if length < window:
        return []
    return list(range(0, length - window + 1, window))


@dataclass
class DataConfig:
    root: str
    subdir: str
    channels: int
    window: int
    seed: int
    return_ct: bool
    eps: float = 1e-8


def preprocess_window(window: np.ndarray, eps: float) -> np.ndarray:
    processed = np.asarray(window, dtype=np.float32)
    processed = processed - processed.mean(axis=0, keepdims=True)
    local_std = processed.std(axis=0, keepdims=True)
    processed = processed / (local_std + eps)
    return processed


def class_dir(cfg: DataConfig, class_name: str) -> Path:
    return Path(cfg.root) / class_name / cfg.subdir


def list_npy_files(cfg: DataConfig, class_name: str) -> list[str]:
    directory = class_dir(cfg, class_name)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    files = sorted(str(path) for path in directory.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in: {directory}")
    return files


def load_npy_mmap(path: str, cache: dict[str, np.ndarray], cfg: DataConfig) -> np.ndarray:
    if path not in cache:
        array = np.load(path, mmap_mode="r")
        if array.ndim != 2 or int(array.shape[1]) != int(cfg.channels):
            raise ValueError(f"Invalid array shape in {path}: {array.shape}")
        cache[path] = array
    return cache[path]


def load_window(path: str, start: int, cfg: DataConfig, cache: dict[str, np.ndarray]) -> np.ndarray:
    window = np.asarray(load_npy_mmap(path, cache, cfg)[start:start + cfg.window, :], dtype=np.float32)
    if int(window.shape[0]) != int(cfg.window):
        raise ValueError(f"Window length mismatch in {path}: {window.shape[0]} != {cfg.window}")
    return window


def build_index(files_with_label: list[tuple[str, int]], cfg: DataConfig) -> list[tuple[str, int, int]]:
    cache: dict[str, np.ndarray] = {}
    index = []
    for file_path, label in files_with_label:
        array = load_npy_mmap(file_path, cache, cfg)
        for start in starts_for_length(int(array.shape[0]), cfg.window):
            index.append((file_path, label, int(start)))
    return index


class WindowDataset(Dataset):
    def __init__(self, index: list[tuple[str, int, int]], cfg: DataConfig):
        self.index = index
        self.cfg = cfg
        self.cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.index)


    def __getitem__(self, idx: int):
        file_path, label, start = self.index[idx]
        window = preprocess_window(load_window(file_path, start, self.cfg, self.cache), self.cfg.eps)
        if self.cfg.return_ct:
            window = window.T
        return torch.from_numpy(window), torch.tensor(label, dtype=torch.long)


def split_files_for_class(files: list[str], rng: random.Random) -> tuple[list[str], list[str], list[str]]:
    if len(files) != 5:
        raise ValueError(f"Expected 5 files per class, got n={len(files)}")
    shuffled = files[:]
    rng.shuffle(shuffled)
    return shuffled[:3], shuffled[3:4], shuffled[4:5]


def make_loaders(classes: list[str], cfg: DataConfig, batch_size: int, num_workers: int, loader_seed: int):
    rng = random.Random(cfg.seed)
    train_files, val_files, test_files = [], [], []
    per_class = {}
    for label, class_name in enumerate(classes):
        files = list_npy_files(cfg, class_name)
        train_split, val_split, test_split = split_files_for_class(files, rng)
        train_files += [(path, label) for path in train_split]
        val_files += [(path, label) for path in val_split]
        test_files += [(path, label) for path in test_split]
        per_class[class_name] = {"files": len(files), "train_files": len(train_split), "val_files": len(val_split), "test_files": len(test_split)}
    train_index = build_index(train_files, cfg)
    val_index = build_index(val_files, cfg)
    test_index = build_index(test_files, cfg)
    train_ds = WindowDataset(train_index, cfg)
    val_ds = WindowDataset(val_index, cfg)
    test_ds = WindowDataset(test_index, cfg)
    generator = torch.Generator().manual_seed(int(loader_seed))
    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker if num_workers > 0 else None)
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    meta = {
        "split_files": {
            "train": [{"file": path, "label": int(label), "class": classes[int(label)]} for path, label in train_files],
            "val": [{"file": path, "label": int(label), "class": classes[int(label)]} for path, label in val_files],
            "test": [{"file": path, "label": int(label), "class": classes[int(label)]} for path, label in test_files],
        },
        "window_stride": int(cfg.window),
        "train_files": len(train_files),
        "val_files": len(val_files),
        "test_files": len(test_files),
        "train_samples": len(train_index),
        "val_samples": len(val_index),
        "test_samples": len(test_index),
        "per_class": per_class,
    }
    return train_loader, val_loader, test_loader, meta

class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=self.dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.dilation * (self.kernel_size - 1), 0)))


def wavenet_receptive_field(kernel_size: int, dilations: list[int], downsample_factor: int = 1) -> int:
    return int(downsample_factor) * (1 + (int(kernel_size) - 1) * sum(int(dilation) for dilation in dilations))


class WaveNetResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv_tanh = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv_sig = CausalConv1d(channels, channels, kernel_size, dilation)
        self.conv_1x1 = nn.Conv1d(channels, channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gated = torch.tanh(self.conv_tanh(x)) * torch.sigmoid(self.conv_sig(x))
        gated = self.dropout(gated)
        out = self.bn(self.conv_1x1(gated))
        return out + x, out


class WaveNetClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_channels: int,
        num_filters: int,
        kernel_size: int,
        number_of_blocks: int,
        residuals_per_block: int,
        downsample_factor: int,
        pool_type: str,
        dropout: float,
    ):
        super().__init__()
        if downsample_factor > 1:
            if pool_type == "avg":
                self.pool = nn.AvgPool1d(downsample_factor, downsample_factor)
            elif pool_type == "max":
                self.pool = nn.MaxPool1d(downsample_factor, downsample_factor)
            else:
                raise ValueError("pool_type must be 'avg' or 'max'")
        else:
            self.pool = None
        self.dilations = [2 ** (i % residuals_per_block) for i in range(number_of_blocks * residuals_per_block)]
        self.receptive_field = wavenet_receptive_field(kernel_size, self.dilations, downsample_factor)
        if self.receptive_field > WINDOW:
            raise ValueError(f"WaveNet receptive field ({self.receptive_field}) must be <= WINDOW ({WINDOW}).")
        self.in_proj = nn.Conv1d(input_channels, num_filters, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                WaveNetResidualBlock(num_filters, kernel_size, dilation, dropout)
                for dilation in self.dilations
            ]
        )
        self.head_conv1 = nn.Conv1d(num_filters, num_filters, kernel_size=1)
        self.head_bn1 = nn.BatchNorm1d(num_filters)
        self.head_conv2 = nn.Conv1d(num_filters, num_filters, kernel_size=1)
        self.head_bn2 = nn.BatchNorm1d(num_filters)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_filters, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        if self.pool is not None:
            x = self.pool(x)
        x = self.in_proj(x)
        skips = []
        for block in self.blocks:
            x, skip = block(x)
            skips.append(skip)
        x = F.relu(torch.stack(skips, dim=0).sum(dim=0))
        x = F.relu(self.head_bn1(self.head_conv1(x)))
        x = F.relu(self.head_bn2(self.head_conv2(x)))
        return self.fc(self.gap(x).squeeze(-1))


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module, n_class: int):
    model.eval()
    total_loss = 0.0
    y_true, y_pred, y_probs = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            total_loss += loss.item() * xb.size(0)
            y_true.append(yb.cpu().numpy())
            y_pred.append(preds.cpu().numpy())
            y_probs.append(probs.cpu().numpy())
    y_true = np.concatenate(y_true) if y_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(y_pred) if y_pred else np.array([], dtype=np.int64)
    y_probs = np.concatenate(y_probs) if y_probs else np.empty((0, n_class), dtype=np.float32)
    loss = total_loss / max(len(loader.dataset), 1)
    acc = float((y_true == y_pred).mean()) if y_true.size else 0.0
    return loss, acc, y_true, y_pred, y_probs


WINDOW = 1024
N_CHANNELS = 3
SEEDS = [42]
SPLIT_SEED = 42
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
NUM_WORKERS = 0
USE_AMP = False
NUM_FILTERS = 64
KERNEL_SIZE = 2
NUMBER_OF_BLOCKS = 1
RESIDUALS_PER_BLOCK = 4
DOWNSAMPLE_FACTOR = 4
POOL_TYPE = "avg"
DROPOUT = 0.0


def run_seed(global_seed: int, output_root: str) -> dict:
    os.makedirs(output_root, exist_ok=True)
    dataset_root = prepare_dataset_root()
    subdir = Path(KAGGLE_DATASET_SUBDIR)
    classes = sorted(path.name for path in Path(dataset_root).iterdir() if path.is_dir() and (path / subdir).is_dir() and any((path / subdir).glob("*.npy")))
    cfg = DataConfig(
        root=dataset_root,
        subdir=KAGGLE_DATASET_SUBDIR,
        channels=N_CHANNELS,
        window=WINDOW,
        seed=SPLIT_SEED,
        return_ct=False,
    )
    set_global_determinism(global_seed)
    train_loader, val_loader, test_loader, meta = make_loaders(classes, cfg, BATCH_SIZE, NUM_WORKERS, global_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = os.path.join(output_root, f"seed{global_seed}")
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    version = f"seed{global_seed}"
    artifact_prefix = f"{DATASET_NAME}_{MODEL_NAME}"
    checkpoint_path = os.path.join(run_dir, f"best_{artifact_prefix}.pt")
    model = WaveNetClassifier(
        num_classes=len(classes),
        input_channels=N_CHANNELS,
        num_filters=NUM_FILTERS,
        kernel_size=KERNEL_SIZE,
        number_of_blocks=NUMBER_OF_BLOCKS,
        residuals_per_block=RESIDUALS_PER_BLOCK,
        downsample_factor=DOWNSAMPLE_FACTOR,
        pool_type=POOL_TYPE,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_criterion = nn.CrossEntropyLoss()
    eval_criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=8)
    scaler = make_scaler(bool(USE_AMP and device.type == "cuda"), device.type)
    use_amp = bool(USE_AMP and device.type == "cuda" and scaler is not None)

    history = {"loss": [], "acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = -1.0
    best_epoch = -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with make_autocast(True, device.type):
                    logits = model(xb)
                    loss = train_criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = train_criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item() * xb.size(0)
            total_correct += (preds == yb).sum().item()
            total_seen += xb.size(0)
        train_loss = total_loss / max(total_seen, 1)
        train_acc = total_correct / max(total_seen, 1)
        val_loss, val_acc, _, _, _ = evaluate_model(model, val_loader, device, eval_criterion, len(classes))
        scheduler.step(val_loss)
        history["loss"].append(float(train_loss))
        history["acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        print(f"Epoch {epoch:03d}/{EPOCHS} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = float(val_acc)
            best_epoch = int(epoch)
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_epoch": best_epoch,
                "best_val_acc": best_val_acc,
                "config": {
                    "dataset_name": DATASET_NAME,
                    "model_name": MODEL_NAME,
                    "global_seed": global_seed,
                    "data": asdict(cfg),
                    "training": {
                        "batch_size": BATCH_SIZE,
                        "epochs": EPOCHS,
                        "learning_rate": LEARNING_RATE,
                        "num_workers": NUM_WORKERS,
                        "global_seed": global_seed,
                        "split_seed": SPLIT_SEED,
                        "local_centering": True,
                        "local_scaling": True,
                    },
                    "model": {
                        "num_filters": NUM_FILTERS,
                        "kernel_size": KERNEL_SIZE,
                        "number_of_blocks": NUMBER_OF_BLOCKS,
                        "residuals_per_block": RESIDUALS_PER_BLOCK,
                        "downsample_factor": DOWNSAMPLE_FACTOR,
                        "pool_type": POOL_TYPE,
                        "dropout": DROPOUT,
                    },
                    "use_amp": USE_AMP,
                },
                "meta": meta,
                "classes": classes,
            }, checkpoint_path)

    payload = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(payload["model_state_dict"])
    val_loss, val_acc, _, _, _ = evaluate_model(model, val_loader, device, eval_criterion, len(classes))
    test_loss, test_acc, test_true, test_pred, test_probs = evaluate_model(model, test_loader, device, eval_criterion, len(classes))
    history["best_epoch"] = int(payload["best_epoch"])
    history["best_val_acc"] = float(payload["best_val_acc"])
    history["best_val_loss"] = float(val_loss)
    history["test_loss"] = float(test_loss)
    history["test_acc"] = float(test_acc)
    history["run_dir"] = run_dir
    history["version"] = version

    scores = build_scores(test_true, test_pred)
    run_info = {
        "dataset_name": DATASET_NAME,
        "model_name": MODEL_NAME,
        "global_seed": global_seed,
        "split_seed": SPLIT_SEED,
        "version": version,
        "device": str(device),
        "classes": classes,
        "best_epoch": history["best_epoch"],
        "best_val_acc": history["best_val_acc"],
        "best_val_loss": history["best_val_loss"],
        "test_loss": history["test_loss"],
        "test_acc": history["test_acc"],
        "dataset_root": dataset_root,
        "config": payload["config"],
        "meta": meta,
    }
    with open(os.path.join(run_dir, f"history_{artifact_prefix}.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with open(os.path.join(run_dir, f"run_info_{artifact_prefix}.json"), "w", encoding="utf-8") as handle:
        json.dump(run_info, handle, indent=2)
    with open(os.path.join(run_dir, f"scores_{artifact_prefix}.json"), "w", encoding="utf-8") as handle:
        json.dump(scores, handle, indent=2)
    plot_performance(history, os.path.join(run_dir, f"learning_curve_{artifact_prefix}"), f"Learning Curve {DATASET_NAME} {MODEL_NAME}")
    plot_confusion_matrix(test_true, test_probs, os.path.join(run_dir, f"confusion_matrix_{artifact_prefix}_test"), f"Confusion Matrix {DATASET_NAME} {MODEL_NAME} test")
    print(json.dumps({"run_dir": run_dir, "scores": scores}, indent=2))
    return {"seed": global_seed, "global_seed": global_seed, "split_seed": SPLIT_SEED, "run_dir": run_dir, "scores": scores}


def write_five_seed_stats(results: list[dict], output_dir: str) -> str:
    metrics = ["accuracy", "precision", "recall", "f1score"]
    stats_path = os.path.join(output_dir, f"five_seed_stats_{DATASET_NAME}_{MODEL_NAME}.txt")
    lines = [
        f"Dataset: {DATASET_NAME}",
        f"Model: {MODEL_NAME}",
        f"Seeds: {', '.join(str(seed) for seed in SEEDS)}",
        "",
        "Per-seed scores:",
    ]
    for item in results:
        scores = item.get("scores", {})
        parts = [f"seed{item.get('seed')}"]
        for metric in metrics:
            if metric in scores:
                parts.append(f"{metric}={float(scores[metric]):.6f}")
        lines.append("  " + ", ".join(parts))

    lines.extend(["", "Mean +- std:"])
    summary = {}
    for metric in metrics:
        values = np.asarray([float(item["scores"][metric]) for item in results if metric in item.get("scores", {})], dtype=np.float64)
        if values.size == 0:
            continue
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if values.size > 1 else 0.0
        summary[metric] = {"mean": mean, "std": std}
        lines.append(f"  {metric}: {mean:.6f} +- {std:.6f}")

    with open(stats_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return stats_path

def main() -> None:
    os.makedirs(KAGGLE_HISTORY_DIR, exist_ok=True)
    results = []
    for seed in SEEDS:
        print(f"\n===== Training seed {seed}/{SEEDS[-1]} =====")
        results.append(run_seed(seed, KAGGLE_HISTORY_DIR))

    stats_path = write_five_seed_stats(results, KAGGLE_HISTORY_DIR)
    zip_path = os.path.join(KAGGLE_HISTORY_DIR, f"{DATASET_NAME}_{MODEL_NAME}_seeds1_5.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(stats_path, Path(stats_path).relative_to(KAGGLE_HISTORY_DIR))
        for seed in SEEDS:
            seed_dir = Path(KAGGLE_HISTORY_DIR) / f"seed{seed}"
            for path in seed_dir.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(KAGGLE_HISTORY_DIR))
    summary_path = os.path.join(KAGGLE_HISTORY_DIR, f"summary_{DATASET_NAME}_{MODEL_NAME}_seeds1_5.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump({"zip_path": zip_path, "stats_path": stats_path, "results": results}, handle, indent=2)
    print(json.dumps({"zip_path": zip_path, "summary_path": summary_path, "stats_path": stats_path, "results": results}, indent=2))


if __name__ == "__main__":
    main()
