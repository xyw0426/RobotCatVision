"""RobotCat V2 评估（也可用 --model-version v1 在同一指标下评估 V1，方便对比）。

默认评估 V2：
    python training/evaluate_v2.py --manifest data/mixed_fer/manifest.csv

在完全相同的指标下评估 V1（结果写到 outputs/v2/v1_reference/，
不会覆盖 training/outputs/ 里 V1 原有的评估结果）：
    python training/evaluate_v2.py --model-version v1 --manifest data/mixed_fer/manifest.csv

默认在 --manifest 指定的清单 test 划分评估。验证集调试可加 --manifest-split val。

输出：metrics.json（Accuracy、Macro-F1、各类 precision/recall/F1、
CPU 单张延迟）、classification_report.txt、confusion_matrix.png。
完整程序 FPS 需要在同一台电脑、同一摄像头场景下运行 main.py 自行记录。
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)

from model import EmotionCNN  # noqa: E402
from model_v2 import EmotionCNNV2  # noqa: E402
from train_v2 import (  # noqa: E402
    BASE_DIR,
    LABELS,
    NUM_CLASSES,
    OUTPUT_DIR,
    ManifestDataset,
    get_device,
    load_manifest,
)

MODELS = {
    "v1": {
        "class": EmotionCNN,
        "path": BASE_DIR / "training" / "outputs" / "emotion_cnn_v1.pth",
        "output_dir": OUTPUT_DIR / "v1_reference",
    },
    "v2": {
        "class": EmotionCNNV2,
        "path": OUTPUT_DIR / "emotion_cnn_v2.pth",
        "output_dir": OUTPUT_DIR,
    },
}


def predict_all(model, dataset, device, batch_size, workers):
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers
    )

    y_true = []
    y_pred = []

    with torch.inference_mode():
        for images, labels in loader:
            outputs = model(images.to(device))

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(outputs.argmax(dim=1).cpu().numpy().tolist())

    return np.array(y_true), np.array(y_pred)


def report(y_true, y_pred, output_dir, suffix, title):
    label_ids = list(range(NUM_CLASSES))

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=label_ids, average="macro", zero_division=0)
    )

    per_class = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=LABELS,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    text = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=LABELS,
        digits=4,
        zero_division=0,
    )

    print(f"\n[{title}] samples: {len(y_true)}")
    print(f"Accuracy: {accuracy:.2%} | Macro-F1: {macro_f1:.4f}\n")
    print(text)

    (output_dir / f"classification_report{suffix}.txt").write_text(
        text, encoding="utf-8"
    )

    cm = confusion_matrix(y_true, y_pred, labels=label_ids, normalize="true")

    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", values_format=".2f", xticks_rotation=45, colorbar=True
    )
    ax.set_title(f"RobotCat EmotionCNN - {title} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / f"confusion_matrix{suffix}.png", dpi=180)
    plt.close()

    return {
        "samples": int(len(y_true)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": {name: per_class[name] for name in LABELS},
    }


def measure_cpu_latency(model, runs, warmup=30):
    """单张 [1,1,48,48] 在 CPU 上的纯模型前向延迟（毫秒）。"""

    model = model.to("cpu").eval()
    sample = torch.rand(1, 1, 48, 48)

    times = []

    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)

        for _ in range(runs):
            start = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - start) * 1000.0)

    times = np.array(times)

    return {
        "runs": runs,
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "torch_threads": torch.get_num_threads(),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RobotCat emotion CNN")

    parser.add_argument("--model-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--model-path", default=None, help="覆盖默认权重路径")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-split", choices=["val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--latency-runs", type=int, default=300)

    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.latency_runs < 1:
        parser.error("batch size and latency runs must be positive, and workers >= 0")
    return args


def main():
    args = parse_args()

    spec = MODELS[args.model_version]
    model_path = Path(args.model_path) if args.model_path else spec["path"]
    output_dir = spec["output_dir"]

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    device = get_device(args.device)
    print("Device:", device)
    print("Model:", args.model_version, model_path)

    manifest = load_manifest(args.manifest)
    split = args.manifest_split
    held_out = manifest[manifest["split"] == split]
    if set(held_out["label"]) != set(range(NUM_CLASSES)):
        raise ValueError(f"Manifest {split} split must contain all seven classes")

    model = spec["class"](num_classes=NUM_CLASSES).to(device)

    # strict=True：权重与网络不匹配时立即报错
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True),
        strict=True,
    )
    model.eval()

    parameters = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {parameters:,}")

    with model_path.open("rb") as weights_file:
        model_sha256 = hashlib.sha256(weights_file.read()).hexdigest()
    metrics = {
        "model_sha256": model_sha256,
        "model_version": args.model_version,
        "model_path": str(model_path),
        "parameters": parameters,
        "device": str(device),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
    }

    metrics["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred = predict_all(
        model,
        ManifestDataset(held_out, augment=False),
        device,
        args.batch_size,
        args.workers,
    )
    suffix = "" if split == "test" else "_manifest_val"
    metrics[f"manifest_{split}"] = report(
        y_true, y_pred, output_dir, suffix, f"Manifest {split}"
    )

    # ---- CPU 单张延迟 ----
    latency = measure_cpu_latency(model, args.latency_runs)
    metrics["cpu_latency"] = latency

    print(
        f"CPU single-image latency: median {latency['median_ms']:.2f} ms, "
        f"p95 {latency['p95_ms']:.2f} ms ({latency['torch_threads']} threads)"
    )

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    print("\nSaved to:", output_dir)


if __name__ == "__main__":
    main()
