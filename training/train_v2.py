"""RobotCat EmotionCNN V2 训练入口。

与 train.py 完全独立：模型换成 EmotionCNNV2，所有输出都写到
training/outputs/v2/<run-name>/，不会触碰 V1 的权重和结果。

--manifest 指定图片清单。train 用于训练，val 用于选取最佳权重，
test 留给独立评估。输入图片应为裁好的人脸，标签按 RobotCat 的 0–6 编号。
V2 训练只读取新数据清单中的图片。

示例（仓库根目录）：
    python training/train_v2.py --manifest data/mixed_fer/manifest.csv --run-name mixed_fer_001
"""

import argparse
import csv
import hashlib
import json
import platform
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import (  # noqa: E402
    DataLoader,
    Dataset,
    WeightedRandomSampler,
    ConcatDataset,
    RandomSampler,
)
from sklearn.metrics import f1_score  # noqa: E402

from model_v2 import EmotionCNNV2  # noqa: E402

# ==========================================
# 1. 基础配置
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE_DIR / "training" / "outputs" / "v2"
MODEL_PATH = OUTPUT_DIR / "emotion_cnn_v2.pth"

NUM_CLASSES = 7
IMAGE_SIZE = 48
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

MANIFEST_COLUMNS = ["image_path", "label", "split", "source", "subject_id"]
MANIFEST_SPLITS = {"train", "val", "test"}


def get_device(requested="auto"):
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available on this machine")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available on this machine")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ==========================================
# 2. 数据增强（只用于训练集）
# ==========================================


def augment_image(image):
    """image: uint8 [48, 48]。随机翻转、轻微旋转、平移、亮度/对比度变化。"""

    if random.random() < 0.5:
        image = image[:, ::-1]

    angle = random.uniform(-10.0, 10.0)
    shift_x = random.uniform(-4.0, 4.0)
    shift_y = random.uniform(-4.0, 4.0)

    center = (IMAGE_SIZE / 2.0, IMAGE_SIZE / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    matrix[0, 2] += shift_x
    matrix[1, 2] += shift_y

    image = cv2.warpAffine(
        np.ascontiguousarray(image),
        matrix,
        (IMAGE_SIZE, IMAGE_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    contrast = random.uniform(0.8, 1.2)
    brightness = random.uniform(-20.0, 20.0)

    image = image.astype(np.float32) * contrast + brightness

    return np.clip(image, 0, 255).astype(np.uint8)


# ==========================================
# 3. 数据集
# ==========================================


class BaseFaceDataset(Dataset):
    """子类需要提供 self.labels（int64 数组）和 load_image(index)。"""

    def __init__(self, augment=False):
        self.augment = augment
        self.labels = np.zeros(0, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def load_image(self, index):
        raise NotImplementedError

    def __getitem__(self, index):
        image = self.load_image(index)

        if self.augment:
            image = augment_image(image)

        # [1, 48, 48]，float32，像素范围 [0, 1]
        tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).float()

        return tensor / 255.0, int(self.labels[index])


class ManifestDataset(BaseFaceDataset):
    """图片文件 + 清单，按需读取，不把整个数据集放进内存。"""

    def __init__(self, dataframe, augment=False):
        super().__init__(augment)

        self.paths = dataframe["image_path"].tolist()
        self.labels = dataframe["label"].to_numpy(dtype=np.int64)

    def load_image(self, index):
        path = self.paths[index]

        # np.fromfile + imdecode：路径含中文时 cv2.imread 在 Windows 上会失败
        data = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None

        if image is None:
            raise RuntimeError(f"Cannot read image: {path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
            if image.shape[0] >= IMAGE_SIZE and image.shape[1] >= IMAGE_SIZE:
                interpolation = cv2.INTER_AREA
            else:
                interpolation = cv2.INTER_LINEAR

            image = cv2.resize(
                image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=interpolation
            )

        return image


class GrayFaceCacheDataset(BaseFaceDataset):
    """A read-only map of 48×48 uint8 crops with labels stored independently."""

    def __init__(self, directory, augment=False):
        super().__init__(augment)
        self.labels = np.load(directory / "labels.npy", mmap_mode="r", allow_pickle=False)
        path = directory / "pixels.bin"
        if (
            self.labels.ndim != 1
            or self.labels.dtype.kind not in "iu"
            or not len(self.labels)
            or self.labels.min() < 0
            or self.labels.max() >= NUM_CLASSES
            or path.stat().st_size != len(self.labels) * IMAGE_SIZE**2
        ):
            raise ValueError(f"Invalid face cache: {directory}")
        self.images = np.memmap(path, dtype=np.uint8, mode="r",
                                shape=(len(self.labels), IMAGE_SIZE, IMAGE_SIZE))

    def load_image(self, index):
        return self.images[index].copy()


def load_manifest(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, dtype=str, keep_default_na=False)

    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing columns: {missing}")

    for column in df:
        df[column] = df[column].str.strip()
    if df.empty or (df[["image_path", "source"]] == "").any().any():
        raise ValueError("Manifest requires rows with nonempty image_path and source")

    if not df["label"].isin(map(str, range(NUM_CLASSES))).all():
        raise ValueError("Manifest labels must be in 0..6 (RobotCat numbering)")
    df["label"] = df["label"].astype(int)

    bad_splits = set(df["split"].unique()) - MANIFEST_SPLITS
    if bad_splits:
        raise ValueError(f"Unknown split values in manifest: {sorted(bad_splits)}")

    df["image_path"] = df["image_path"].map(
        lambda image_path: str((path.parent / image_path).resolve())
    )
    if df["image_path"].duplicated().any():
        raise ValueError("Manifest contains repeated image paths")
    for column in ("subject_id", "video_id", "duplicate_group_id"):
        if column not in df.columns:
            continue
        known = df[df[column] != ""]
        keys = [column] if column == "duplicate_group_id" else ["source", column]
        split_counts = known.groupby(keys)["split"].nunique()
        if (split_counts > 1).any():
            raise ValueError(f"Manifest {column} groups overlap across splits")
    return df


def class_counts(labels):
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    return dict(zip(LABELS, counts.tolist()))


# ==========================================
# 4. 训练 / 验证
# ==========================================


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    y_true = []
    y_pred = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(outputs.argmax(dim=1).cpu().numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    accuracy = float((y_true == y_pred).mean())
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0,
        )
    )

    return total_loss / len(y_true), accuracy, macro_f1


# ==========================================
# 5. 训练曲线
# ==========================================


def save_curves(history, run_dir):
    epochs = [row[0] for row in history]

    series = {
        "loss_curve.png": (
            [row[1] for row in history],
            [row[3] for row in history],
            "Loss",
        ),
        "accuracy_curve.png": (
            [row[2] * 100 for row in history],
            [row[4] * 100 for row in history],
            "Accuracy (%)",
        ),
    }

    for name, (train_values, val_values, ylabel) in series.items():
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, train_values, label="Train")
        plt.plot(epochs, val_values, label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"RobotCat EmotionCNN V2 - {ylabel}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(run_dir / name, dpi=160)
        plt.close()


def save_history(history, run_dir):
    with open(
        run_dir / "training_history.csv", "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "val_macro_f1",
                "lr",
            ]
        )

        writer.writerows(history)


# ==========================================
# 6. 主训练程序
# ==========================================


def parse_args():
    parser = argparse.ArgumentParser(description="Train RobotCat EmotionCNN V2")

    parser.add_argument("--run-name", default="run_001")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="新数据清单 CSV（image_path,label,split,source,subject_id）",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--selection-metric", choices=["macro_f1", "accuracy"], default="macro_f1")
    parser.add_argument("--target-accuracy", type=float,
                        help="达到此验证集准确率后结束实验")
    parser.add_argument("--backbone", choices=["v2", "resnet18"], default="v2")
    parser.add_argument("--train-cache", type=Path, action="append", default=[],
                        help="额外训练图像缓存目录，可多次指定")
    parser.add_argument("--samples-per-epoch", type=int, help="每轮从训练数据抽取的样本上限")
    parser.add_argument("--external-fraction", type=float, help="训练采样中外部缓存的期望占比")
    parser.add_argument("--batch-size", type=int, default=128, help="128 / 64 / 32")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--imbalance",
        choices=["none", "weighted-loss", "balanced-sampler"],
        default="none",
        help="每次实验只开一项，便于判断是哪项带来的变化",
    )
    parser.add_argument("--class-weight-power", type=float, default=1.0,
                        help="加权损失的逆频率指数，0.5 表示平方根加权")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--resume", default=None, help="last_checkpoint.pt 路径（断点续训）"
    )
    initialization.add_argument(
        "--init-weights", type=Path, help="加载纯 state_dict 开始新的微调实验"
    )

    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_name):
        parser.error("--run-name must be a single directory name using letters, digits, _ or -")
    if min(args.epochs, args.patience) < 1 or args.batch_size < 2 or args.workers < 0:
        parser.error("epochs and patience must be positive, batch size >= 2, and workers >= 0")
    if args.lr <= 0 or args.weight_decay < 0:
        parser.error("learning rate must be positive and weight decay >= 0")
    if not 0.0 <= args.class_weight_power <= 1.0:
        parser.error("--class-weight-power must be between 0 and 1")
    if args.imbalance != "weighted-loss" and args.class_weight_power != 1.0:
        parser.error("--class-weight-power requires --imbalance weighted-loss")
    if args.samples_per_epoch is not None and args.samples_per_epoch < 2:
        parser.error("--samples-per-epoch must be at least 2")
    if args.external_fraction is not None and (
        not 0.0 < args.external_fraction < 1.0
        or not args.train_cache
        or args.imbalance == "balanced-sampler"
    ):
        parser.error("--external-fraction needs caches, a fraction in (0, 1), and no balanced sampler")
    if args.target_accuracy is not None and (
        not 0.0 < args.target_accuracy <= 1.0 or args.selection_metric != "accuracy"
    ):
        parser.error("--target-accuracy requires accuracy selection and a target in (0, 1]")
    return args


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_dir = OUTPUT_DIR / args.run_name

    if run_dir.is_symlink() or not run_dir.resolve().is_relative_to(OUTPUT_DIR.resolve()):
        raise ValueError(f"Run path must be a directory in {OUTPUT_DIR}")
    if args.resume:
        checkpoint_path = Path(args.resume).resolve()
        if checkpoint_path.parent != run_dir.resolve() or not (run_dir / "best_model.pth").is_file():
            raise ValueError("--resume must point to a checkpoint in the named run with best_model.pth")
    elif run_dir.exists():
        raise FileExistsError(f"{run_dir} already exists. Use a new --run-name, or --resume.")

    device = get_device(args.device)

    print("=" * 55)
    print("RobotCat EmotionCNN V2 Training")
    print("=" * 55)
    print(f"Device: {device}")

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # ---------- 数据 ----------
    print("\nLoading dataset...", flush=True)

    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    training_rows = manifest[manifest["split"] == "train"]
    validation_rows = manifest[manifest["split"] == "val"]
    for split, rows in (("train", training_rows), ("val", validation_rows)):
        if set(rows["label"]) != set(range(NUM_CLASSES)):
            raise ValueError(f"Manifest {split} split must contain all seven classes")
    train_dataset = ManifestDataset(training_rows, augment=True)
    primary_count = len(train_dataset)
    train_datasets = [train_dataset]
    cache_reports = {}
    for cache in args.train_cache:
        cache = cache.resolve()
        if str(cache) in cache_reports:
            raise ValueError(f"Repeated training cache: {cache}")
        metadata = (cache / "preparation.json").read_bytes()
        if json.loads(metadata).get("protected_manifest_sha256") != manifest_sha256:
            raise ValueError(f"Training cache was checked against a different manifest: {cache}")
        dataset = GrayFaceCacheDataset(cache, augment=True)
        train_datasets.append(dataset)
        cache_reports[str(cache)] = {
            "counts": class_counts(dataset.labels),
            "sha256": hashlib.sha256(metadata).hexdigest(),
        }
    val_dataset = ManifestDataset(validation_rows, augment=False)
    train_labels = np.concatenate([dataset.labels for dataset in train_datasets])
    if args.train_cache:
        train_dataset = ConcatDataset(train_datasets)
    counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    data_counts = {
        source: {
            split: class_counts(part["label"].to_numpy(dtype=np.int64))
            for split, part in source_rows.groupby("split")
        }
        for source, source_rows in manifest.groupby("source")
    }
    print(f"Training: {len(train_dataset)} | Validation: {len(val_dataset)}")
    print("Train class counts:", dict(zip(LABELS, counts.tolist())))

    pin_memory = device.type == "cuda"

    sampler = None
    class_weights = None
    sample_count = min(args.samples_per_epoch or len(train_dataset), len(train_dataset))

    if args.imbalance == "weighted-loss":
        # 由训练集频率计算。指数 1 保留原有的完整逆频率加权。
        frequencies = counts / len(train_labels)
        if args.external_fraction is not None:
            primary = np.bincount(train_labels[:primary_count], minlength=NUM_CLASSES)
            external = counts - primary
            frequencies = (
                (1.0 - args.external_fraction) * primary / primary_count
                + args.external_fraction * external / (len(train_labels) - primary_count)
            )
        inverse_frequency = 1.0 / (NUM_CLASSES * frequencies)
        class_weights = np.power(inverse_frequency, args.class_weight_power)
    elif args.imbalance == "balanced-sampler":
        sample_weights = 1.0 / np.maximum(counts, 1)[train_labels]
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=sample_count,
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    if sampler is None and sample_count < len(train_dataset):
        sampler = RandomSampler(train_dataset, replacement=False, num_samples=sample_count)
    if args.external_fraction is not None:
        extra_count = len(train_dataset) - primary_count
        probabilities = torch.empty(len(train_dataset), dtype=torch.double)
        probabilities[:primary_count] = (1.0 - args.external_fraction) / primary_count
        probabilities[primary_count:] = args.external_fraction / extra_count
        sampler = WeightedRandomSampler(
            probabilities, num_samples=sample_count, replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        # 训练态 BatchNorm1d 不能处理只剩 1 个样本的最后一批
        drop_last=sample_count % args.batch_size == 1,
        num_workers=args.workers,
        pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
        persistent_workers=args.workers > 0,
    )

    # ---------- 模型 / 优化器 ----------
    if args.backbone == "resnet18":
        from model_experimental import ExpressionResNet18
        model = ExpressionResNet18(pretrained=not (args.resume or args.init_weights)).to(device)
    else:
        model = EmotionCNNV2(num_classes=NUM_CLASSES).to(device)
    if args.init_weights:
        weights = torch.load(args.init_weights, map_location=device, weights_only=True)
        model.load_state_dict(weights, strict=True)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    if class_weights is not None:
        train_criterion = nn.CrossEntropyLoss(
            weight=torch.as_tensor(class_weights, dtype=torch.float32).to(device)
        )
    else:
        train_criterion = nn.CrossEntropyLoss()

    # 验证 loss 始终不加权，不同实验之间才可比较
    val_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_score = -1.0
    no_improve = 0
    history = []
    start_epoch = 1

    if args.resume:
        previous_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if previous_config.get("manifest_sha256") != manifest_sha256:
            raise ValueError("Resume requires a run with the same dataset manifest")
        if previous_config.get("cache_reports", {}) != cache_reports:
            raise ValueError("Resume requires the same training caches")
        if previous_config.get("selection_metric", "macro_f1") != args.selection_metric:
            raise ValueError("Resume requires the same selection metric")
        if previous_config.get("backbone", "v2") != args.backbone:
            raise ValueError("Resume requires the same backbone")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint.get("best_score", checkpoint.get("best_f1"))
        no_improve = checkpoint["no_improve"]
        history = checkpoint["history"]

        print(f"Resumed from epoch {checkpoint['epoch']}")

    config = {**vars(args), "manifest": str(manifest_path)}
    config["train_cache"] = [str(path.resolve()) for path in args.train_cache]
    config["cache_reports"] = cache_reports
    if args.init_weights:
        config["init_weights"] = str(args.init_weights.resolve())
        config["init_weights_sha256"] = hashlib.sha256(args.init_weights.read_bytes()).hexdigest()
    config.update(
        {
            "device": str(device),
            "manifest_sha256": manifest_sha256,
            "parameters": total_params,
            "samples_per_epoch": sample_count,
            "train_class_counts": class_counts(train_labels),
            "dataset_class_counts": data_counts,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        }
    )

    if not args.resume:
        run_dir.mkdir(parents=True)
    with open(run_dir / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)

    print("\nStarting training...\n", flush=True)

    # ---------- 训练循环 ----------
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, train_criterion, optimizer, device
        )

        val_loss, val_acc, val_f1 = evaluate(model, val_loader, val_criterion, device)

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2%} | "
            f"Val F1: {val_f1:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"{time.perf_counter() - started:.0f}s",
            flush=True,
        )

        history.append(
            [epoch, train_loss, train_acc, val_loss, val_acc, val_f1, current_lr]
        )

        score = val_acc if args.selection_metric == "accuracy" else val_f1
        if score > best_score + 1e-6:
            best_score = score
            no_improve = 0

            torch.save(model.state_dict(), run_dir / "best_model.pth")

            print(f"  [SAVE] New best model ({args.selection_metric})", flush=True)
        else:
            no_improve += 1

        # 断点续训用的完整 checkpoint：只留在 run 目录，不交给实时程序
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best_score,
                "no_improve": no_improve,
                "history": history,
            },
            run_dir / "last_checkpoint.pt",
        )

        save_history(history, run_dir)

        if args.target_accuracy is not None and val_acc >= args.target_accuracy:
            print(f"[TARGET] Validation accuracy reached {val_acc:.2%}", flush=True)
            break

        if no_improve >= args.patience:
            print(
                f"\n[EARLY STOP] {args.selection_metric} has not improved "
                f"for {args.patience} epochs.",
                flush=True,
            )
            break

    save_history(history, run_dir)
    save_curves(history, run_dir)

    metric_column = 4 if args.selection_metric == "accuracy" else 5
    best_row = max(history, key=lambda row: row[metric_column])

    print("\n" + "=" * 55)
    print("Training completed!")
    print(
        f"Best epoch {best_row[0]}: Val Macro-F1 {best_row[5]:.4f}, "
        f"Val Acc {best_row[4]:.2%}"
    )
    print(f"Results: {run_dir}")
    print(
        "To deploy this run, copy best_model.pth to "
        f"{MODEL_PATH} (plain state_dict) and record its SHA256."
    )
    print("=" * 55)


if __name__ == "__main__":
    main()
