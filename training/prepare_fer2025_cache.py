"""Build a compact FER2025 training cache with held-out overlap checks."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from train_v2 import LABELS, load_manifest

ARCHIVE_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
BANDS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))


def fingerprint(image):
    reduced = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = reduced[:, :-1] > reduced[:, 1:]
    return int.from_bytes(np.packbits(bits.ravel()).tobytes(), "big")


def bands(key):
    return tuple((key >> offset) & ((1 << width) - 1) for offset, width in BANDS)


class ProtectedImages:
    def __init__(self, manifest_path):
        self.exact = set()
        self.references = []
        self.index = [defaultdict(list) for _ in BANDS]
        manifest = load_manifest(manifest_path)
        for row in manifest.itertuples():
            image = cv2.imread(row.image_path, cv2.IMREAD_GRAYSCALE)
            if image is None or image.shape != (48, 48):
                raise ValueError(f"Invalid protected image: {row.image_path}")
            digest = sha256(image.tobytes()).digest()
            if digest in self.exact:
                continue
            self.exact.add(digest)
            if row.split not in {"val", "test"}:
                continue
            patch = image[3:-3, 3:-3].copy()
            if patch.std() < 1:
                continue
            key = fingerprint(image)
            index = len(self.references)
            self.references.append((key, patch))
            for bucket, value in zip(self.index, bands(key)):
                bucket[value].append(index)

    def near_overlap(self, image):
        # At Hamming distance <=4, one of five non-overlapping bands must match.
        for oriented in (image, image[:, ::-1]):
            key = fingerprint(oriented)
            candidates = set()
            for bucket, value in zip(self.index, bands(key)):
                candidates.update(bucket.get(value, ()))
            for index in candidates:
                existing, patch = self.references[index]
                if (key ^ existing).bit_count() <= 4:
                    scores = cv2.matchTemplate(oriented, patch, cv2.TM_CCOEFF_NORMED)
                    if scores.max() >= 0.997:
                        return True
        return False


def read_pairs(path, class_name, archive_label, limit):
    pending = {}
    count = 0
    with tarfile.open(path, mode="r|") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            filename = Path(entry.name)
            if filename.parent != Path(".") or not filename.stem.startswith(class_name + "_"):
                raise ValueError(f"Unexpected archive name: {entry.name}")
            data = archive.extractfile(entry).read()
            if filename.suffix == ".cls":
                if int(data) != archive_label:
                    raise ValueError(f"Unexpected archive label: {entry.name}")
                yield pending.pop(filename.stem)
                count += 1
                if limit is not None and count == limit:
                    return
            elif filename.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                pending[filename.stem] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if pending or (limit is not None and count != limit):
        raise ValueError(f"Incomplete pairs in {path}")


def prepare(args):
    protected = ProtectedImages(args.manifest)
    labels = []
    seen = {}
    conflict_rows = set()
    stats = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".fer2025_") as staging:
        staging = Path(staging)
        raw = staging / "all_pixels.bin"
        cache = staging / "cache"
        cache.mkdir()
        with raw.open("wb") as output:
            for raw_label, name in enumerate(ARCHIVE_LABELS):
                label = LABELS.index(name)
                archive = args.archives / f"{name}.tar"
                report = stats[name] = Counter()
                for image in read_pairs(archive, name, raw_label, args.limit_per_class):
                    report["pairs"] += 1
                    if report["pairs"] % 50000 == 0:
                        print(f"{name}: checked {report['pairs']:,}", flush=True)
                    if image is None:
                        report["invalid_image"] += 1
                        continue
                    interpolation = cv2.INTER_AREA if min(image.shape) >= 48 else cv2.INTER_LINEAR
                    image = cv2.resize(image, (48, 48), interpolation=interpolation)
                    pixels = image.tobytes()
                    digest = sha256(pixels).digest()
                    if digest in protected.exact:
                        report["same_as_existing"] += 1
                    elif digest in seen:
                        report["repeated_external"] += 1
                        other = seen[digest]
                        if labels[other] != label:
                            conflict_rows.add(other)
                    elif protected.near_overlap(image):
                        report["near_heldout"] += 1
                    else:
                        seen[digest] = len(labels)
                        labels.append(label)
                        output.write(pixels)
                print(f"{name}: finished {report['pairs']:,} records", flush=True)
        mask = np.ones(len(labels), dtype=bool)
        mask[list(conflict_rows)] = False
        kept_labels = np.asarray(labels, dtype=np.uint8)[mask]
        if set(kept_labels.tolist()) != set(range(len(LABELS))):
            raise ValueError("External cache needs all seven expression classes")
        np.save(cache / "labels.npy", kept_labels, allow_pickle=False)
        final_pixels = cache / "pixels.bin"
        if conflict_rows:
            images = np.memmap(raw, mode="r", dtype=np.uint8, shape=(len(labels), 48 * 48))
            with final_pixels.open("wb") as output:
                for start in range(0, len(labels), 8192):
                    end = start + 8192
                    output.write(images[start:end][mask[start:end]].tobytes())
            del images
        else:
            raw.rename(final_pixels)
        data = {
            "source": "https://huggingface.co/datasets/imadhavan/FER2025",
            "license": "CC BY-NC 4.0",
            "protected_manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
            "archives": stats,
            "conflicting_unique_crops_removed": len(conflict_rows),
            "retained": len(kept_labels),
            "retained_classes": dict(zip(LABELS, np.bincount(kept_labels, minlength=len(LABELS)).tolist())),
        }
        (cache / "preparation.json").write_text(json.dumps(data, indent=2) + "\n")
        cache.rename(args.output)
    print(f"Cached {len(kept_labels):,} training crops at {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-per-class", type=int)
    args = parser.parse_args()
    if args.output.exists() or (args.limit_per_class is not None and args.limit_per_class < 1):
        parser.error("Use a fresh output and a positive limit")
    prepare(args)


if __name__ == "__main__":
    main()
