"""Prepare a FER2013 + MUTFER2024 manifest with the original FER2013 test set."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
FER_SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}
FER_COUNTS = {"train": 28709, "val": 3589, "test": 3589}
FER_SOURCE = "FER2013"
MUTFER_SOURCE = "MUTFER2024-v2"
LABELS = ("Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")
BYTE_BIT_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


@dataclass
class Sample:
    pixels: bytes
    label: int
    source: str
    origin: str
    image_path: Path | None = None

    @property
    def digest(self):
        return sha256(self.pixels).digest()


def load_fer2013(path):
    splits = {split: [] for split in FER_SPLITS.values()}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, skipinitialspace=True)
        if not {"emotion", "Usage", "pixels"}.issubset(reader.fieldnames or []):
            raise ValueError("FER2013 needs emotion, Usage and pixels columns")
        for index, row in enumerate(reader, 2):
            usage = row["Usage"]
            if usage not in FER_SPLITS or row["emotion"] not in set("0123456"):
                raise ValueError(f"FER2013 row {index} has an invalid split or label")
            values = np.fromstring(row["pixels"], dtype=np.int32, sep=" ")
            if len(values) != 2304 or values.min() < 0 or values.max() > 255:
                raise ValueError(f"FER2013 row {index} has invalid 48x48 pixels")
            splits[FER_SPLITS[usage]].append(
                Sample(values.astype(np.uint8).tobytes(), int(row["emotion"]), FER_SOURCE, f"row:{index}")
            )
    sizes = {split: len(samples) for split, samples in splits.items()}
    if sizes != FER_COUNTS:
        raise ValueError(f"Expected the complete FER2013 split counts {FER_COUNTS}; got {sizes}")
    return splits


def load_mutfer(path):
    samples = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image_path", "label", "split", "source", "source_file"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"MUTFER2024 manifest needs {sorted(required)}")
        for row in reader:
            if row["source"] != MUTFER_SOURCE or row["split"] != "train":
                raise ValueError("Expected the prepared MUTFER2024 training manifest")
            image_path = (path.parent / row["image_path"]).resolve()
            pixels = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if pixels is None or pixels.shape != (48, 48):
                raise ValueError(f"Invalid prepared MUTFER2024 image: {image_path}")
            samples.append(Sample(pixels.tobytes(), int(row["label"]), MUTFER_SOURCE,
                                  row["source_file"], image_path))
    validate_classes("MUTFER2024", samples)
    return samples


def validate_classes(split, samples):
    if {sample.label for sample in samples} != set(range(len(LABELS))):
        raise ValueError(f"{split} must contain all seven classes")


def difference_hashes(faces):
    small = np.array([cv2.resize(face, (9, 8), interpolation=cv2.INTER_AREA) for face in faces])
    bits = (small[:, :, :-1] > small[:, :, 1:]).reshape(-1, 64)
    return np.packbits(bits, axis=1).view(np.uint64).ravel()


def near_overlap(candidates, held_out):
    """Flag near-identical crops, allowing flips and up to three pixels of translation."""
    if not candidates or not held_out:
        return set()
    faces = np.frombuffer(b"".join(s.pixels for s in candidates), dtype=np.uint8).reshape(-1, 48, 48)
    reference_faces = np.frombuffer(
        b"".join(s.pixels for s in held_out), dtype=np.uint8
    ).reshape(-1, 48, 48)
    reference_hashes = difference_hashes(reference_faces)
    bit_count = getattr(np, "bitwise_count", None)
    overlapped = set()
    for oriented in (faces, faces[:, :, ::-1]):
        candidate_hashes = difference_hashes(oriented)
        for start in range(0, len(reference_hashes), 32):
            batch = reference_hashes[start:start + 32]
            differences = batch[:, None] ^ candidate_hashes
            if bit_count is None:
                byte_rows = differences.view(np.uint8).reshape(*differences.shape, 8)
                distances = BYTE_BIT_COUNTS[byte_rows].sum(axis=2)
            else:
                distances = bit_count(differences)
            matches = np.argwhere(distances <= 4)
            for row, candidate in matches:
                if candidate in overlapped:
                    continue
                reference = reference_faces[start + row, 3:-3, 3:-3]
                if reference.std() < 1.0:
                    continue
                score = cv2.matchTemplate(oriented[candidate], reference, cv2.TM_CCOEFF_NORMED)
                if score.max() >= 0.997:
                    overlapped.add(candidate)
    return overlapped


def split_data(fer, mutfer):
    test = fer["test"]
    test_hashes = {sample.digest for sample in test}
    validation = [sample for sample in fer["val"] if sample.digest not in test_hashes]
    holdout_hashes = test_hashes | {sample.digest for sample in validation}

    train_candidates = {}
    conflicting_labels = set()
    removed = Counter()
    for sample in fer["train"] + mutfer:
        digest = sample.digest
        if digest in holdout_hashes:
            removed[f"{sample.source}/holdout_overlap"] += 1
        elif digest in train_candidates:
            removed[f"{sample.source}/train_duplicate"] += 1
            if sample.label != train_candidates[digest].label:
                conflicting_labels.add(digest)
        else:
            train_candidates[digest] = sample

    for digest in conflicting_labels:
        sample = train_candidates.pop(digest)
        removed[f"{sample.source}/conflicting_train_label"] += 1
    removed["FER2013/val_test_overlap"] = len(fer["val"]) - len(validation)
    exact_removed = dict(removed)

    print("Checking validation and training for near-duplicate holdout images", flush=True)
    validation_overlap = near_overlap(validation, test)
    validation = [sample for index, sample in enumerate(validation) if index not in validation_overlap]
    training = list(train_candidates.values())
    training_overlap = near_overlap(training, validation + test)
    near_removed = Counter(training[index].source for index in training_overlap)
    near_removed["FER2013/val_test_overlap"] = len(validation_overlap)
    training = [sample for index, sample in enumerate(training) if index not in training_overlap]
    splits = {"train": training, "val": validation, "test": test}
    for split, samples in splits.items():
        validate_classes(split, samples)
    return splits, exact_removed, dict(near_removed)


def prepare(fer_csv, mutfer_manifest, output):
    fer = load_fer2013(fer_csv)
    mutfer = load_mutfer(mutfer_manifest)
    splits, exact_removed, near_removed = split_data(fer, mutfer)
    fer_hasher = sha256()
    with fer_csv.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            fer_hasher.update(block)
    report = {
        "fer2013_sha256": fer_hasher.hexdigest(),
        "fer2013_input_counts": {split: len(samples) for split, samples in fer.items()},
        "mutfer2024_input_count": len(mutfer),
        "removed_exact_duplicates": exact_removed,
        "removed_near_duplicates": near_removed,
        "splits": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mixed_fer_", dir=output.parent) as temp:
        staged = Path(temp) / "data"
        (staged / "fer_faces").mkdir(parents=True)
        with (staged / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("image_path", "label", "split", "source", "subject_id", "source_file"))
            for split, samples in splits.items():
                counts = {source: Counter() for source in (FER_SOURCE, MUTFER_SOURCE)}
                for index, sample in enumerate(samples, 1):
                    if sample.image_path is None:
                        relative = f"fer_faces/{split}_{index:05d}.png"
                        image = np.frombuffer(sample.pixels, dtype=np.uint8).reshape(48, 48)
                        if not cv2.imwrite(str(staged / relative), image):
                            raise OSError(f"Could not write {relative}")
                    else:
                        try:
                            relative = os.path.relpath(sample.image_path, output)
                        except ValueError:  # A path on a different Windows drive stays absolute.
                            relative = str(sample.image_path)
                    writer.writerow((relative, sample.label, split, sample.source, "", sample.origin))
                    counts[sample.source][sample.label] += 1
                report["splits"][split] = {
                    source: {label: counter[index] for index, label in enumerate(LABELS)}
                    for source, counter in counts.items() if counter
                }
        (staged / "preparation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        staged.rename(output)
    print(" | ".join(f"{split}: {len(samples):,}" for split, samples in splits.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fer-csv", type=Path, default=BASE_DIR / "data" / "fer2013.csv")
    parser.add_argument("--mutfer-manifest", type=Path,
                        default=BASE_DIR / "data" / "mutfer2024" / "train_manifest.csv")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "data" / "mixed_fer")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    prepare(args.fer_csv, args.mutfer_manifest, output)


if __name__ == "__main__":
    main()
