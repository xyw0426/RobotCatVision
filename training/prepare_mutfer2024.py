"""Prepare cropped 48×48 training faces from the MUTFER2024 v2 archive."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
LABEL_IDS = {
    "Angry": 0,
    "Disgusted": 1,
    "Fearful": 2,
    "Happy": 3,
    "Sad": 4,
    "Surprised": 5,
    "Neutral": 6,
}
SOURCE = "MUTFER2024-v2"


def crop_face(frame, detector):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    detections = detector.detect(image).detections
    if len(detections) != 1:
        return None

    box = detections[0].bounding_box
    height, width = frame.shape[:2]
    if min(box.width, box.height) < 32:
        return None
    # Same 1.3× bounding-box margin and resize rule as live inference.
    x1 = max(0, round(box.origin_x - 0.15 * box.width))
    y1 = max(0, round(box.origin_y - 0.15 * box.height))
    x2 = min(width, round(box.origin_x + 1.15 * box.width))
    y2 = min(height, round(box.origin_y + 1.15 * box.height))
    if x2 <= x1 or y2 <= y1:
        return None
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    interpolation = cv2.INTER_AREA if min(gray.shape) >= 48 else cv2.INTER_LINEAR
    return cv2.resize(gray, (48, 48), interpolation=interpolation)


def prepare(archive_path, output_dir):
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(BASE_DIR / "models" / "face_detector.tflite")
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )
    with ZipFile(archive_path) as archive:
        files = []
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.suffix.lower() in {".jpg", ".jpeg"} and path.parent.name in LABEL_IDS:
                files.append((entry, path.parent.name))
        if set(label for _, label in files) != set(LABEL_IDS):
            raise ValueError("Expected JPEG files in all seven official MUTFER2024 class folders")

        # Hold only the small crops in memory until duplicates and label conflicts are resolved.
        samples = {}
        conflicts = set()
        totals = Counter(label for _, label in files)
        discarded = Counter()
        with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
            for index, (entry, label) in enumerate(files, 1):
                raw = np.frombuffer(archive.read(entry), dtype=np.uint8)
                frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                face = crop_face(frame, detector) if frame is not None else None
                if face is None:
                    discarded["decode_or_single_face_check"] += 1
                else:
                    digest = sha256(face.tobytes()).hexdigest()
                    if digest in samples:
                        discarded["duplicate_crop"] += 1
                        if samples[digest][1] != label:
                            conflicts.add(digest)
                    else:
                        samples[digest] = (face, label, PurePosixPath(entry.filename).name)
                if index % 2000 == 0:
                    print(f"Processed {index}/{len(files)} images", flush=True)

    if set(label for key, (_, label, _) in samples.items() if key not in conflicts) != set(LABEL_IDS):
        raise ValueError("All seven classes must remain after preprocessing")

    output_dir.mkdir(parents=True)
    (output_dir / "faces").mkdir()
    counts = Counter()
    rows = []
    for digest, (face, label, source_file) in sorted(samples.items()):
        if digest in conflicts:
            discarded["conflicting_label_crop"] += 1
            continue
        relative_path = f"faces/{digest}.png"
        ok, encoded = cv2.imencode(".png", face)
        if not ok:
            raise RuntimeError(f"Cannot write {relative_path}")
        (output_dir / relative_path).write_bytes(encoded.tobytes())
        rows.append((relative_path, LABEL_IDS[label], "train", SOURCE, "", source_file))
        counts[label] += 1

    with (output_dir / "train_manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image_path", "label", "split", "source", "subject_id", "source_file"))
        writer.writerows(rows)
    report = {
        "source": SOURCE,
        "doi": "10.17632/vxtwysdsjw.2",
        "input_counts": dict(totals),
        "usable_training_counts": dict(counts),
        "discarded": dict(discarded),
        "subject_ids": "The public archive does not include subject IDs.",
    }
    (output_dir / "preparation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(rows)} training faces in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Use a new output directory")
    prepare(args.archive, args.output_dir)


if __name__ == "__main__":
    main()
