"""Verify a submitted checkpoint directly against the original FER2013 PrivateTest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import EmotionCNN
from model_v2 import EmotionCNNV2
from train_v2 import LABELS, get_device

BASE = Path(__file__).resolve().parent / "outputs"
EXPECTED_SHA256 = "3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b"
WEIGHTS = {
    "v1": BASE / "emotion_cnn_v1.pth",
    "v2": BASE / "v2/emotion_cnn_v2.pth",
    "best": BASE / "mix_selection/robotcat_best_mix.pt",
}


def read_private_test(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != EXPECTED_SHA256:
            raise ValueError("FER2013 CSV does not match the recorded original SHA-256.")
    inputs, labels = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Usage"] == "PrivateTest":
                pixels = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ")
                inputs.append(pixels.reshape(1, 48, 48))
                labels.append(int(row["emotion"]))
    if len(labels) != 3589:
        raise ValueError("Expected exactly 3,589 FER2013 PrivateTest examples.")
    return TensorDataset(torch.from_numpy(np.stack(inputs)).float() / 255, torch.tensor(labels))


def load_model(name, device):
    if name == "best":
        return torch.jit.load(str(WEIGHTS[name]), map_location="cpu").to(device).eval()
    constructor = EmotionCNN if name == "v1" else EmotionCNNV2
    model = constructor(num_classes=7)
    model.load_state_dict(torch.load(WEIGHTS[name], weights_only=True, map_location="cpu"))
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fer-csv", type=Path, required=True)
    parser.add_argument("--model", choices=WEIGHTS, default="best")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda", "auto"], default="auto")
    parser.add_argument("--batch-size", type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = get_device(args.device)
    dataset = read_private_test(args.fer_csv)
    model = load_model(args.model, device)
    with torch.inference_mode():
        predictions = torch.cat(
            [model(batch.to(device)).argmax(dim=1).cpu() for batch, _ in DataLoader(
                dataset, batch_size=args.batch_size
            )]
        ).numpy()
    truth = dataset.tensors[1].numpy()
    class_ids = list(range(len(LABELS)))
    scored = {
        "model": args.model,
        "samples": len(truth),
        "correct": int(np.count_nonzero(truth == predictions)),
        "accuracy": accuracy_score(truth, predictions),
        "macro_f1": f1_score(truth, predictions, labels=class_ids, average="macro"),
        "per_class": classification_report(truth, predictions, labels=class_ids, target_names=LABELS,
                                           output_dict=True, zero_division=0),
    }
    print(json.dumps(scored, indent=2))


if __name__ == "__main__":
    main()
