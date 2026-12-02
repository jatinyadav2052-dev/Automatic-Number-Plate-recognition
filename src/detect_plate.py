# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Detect plates in an image and save the annotated image and plate crops."""

import argparse
import csv
import math
import random
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .evaluate_detector import MODEL_PATH, test_images
    from .train_detector import DATA, ROOT, representative_sample, setup_local_caches
else:
    from evaluate_detector import MODEL_PATH, test_images
    from train_detector import DATA, ROOT, representative_sample, setup_local_caches


PREDICTIONS = ROOT / "output" / "predictions"
CROPS = ROOT / "output" / "crops"


def decode_image(data, source="uploaded image"):
    # Decoding bytes also supports filenames with non-ASCII characters on Windows.
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError(f"OpenCV could not read this image: {source}")
    return image


def read_image(path):
    return decode_image(path.read_bytes(), path)


def inference_device():
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def detect_plates(model, image, confidence=0.25, device=None):
    """Return (left, top, right, bottom, confidence) for each plate in a BGR image."""
    if device is None:
        device = inference_device()
    result = model.predict(image, imgsz=416, conf=confidence, device=device, verbose=False)[0]
    height, width = image.shape[:2]
    detections = []
    for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = box
        # Clamp pixel coordinates before drawing or slicing the original image.
        left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
        right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if left < right and top < bottom:
            detections.append((left, top, right, bottom, score))
    return detections


def save_image(path, image):
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError(f"OpenCV could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())


def save_detections(image, stem, detections, prediction_dir=PREDICTIONS, crop_dir=CROPS, missed=()):
    annotated = image.copy()
    crops = []
    for index, (left, top, right, bottom, score) in enumerate(detections, 1):
        cv2.rectangle(annotated, (left, top), (right - 1, bottom - 1), (0, 255, 0), 2)
        cv2.putText(annotated, f"Plate {score:.2f}", (left, max(16, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2, cv2.LINE_AA)
        crop = crop_dir / f"{stem}_plate_{index:02d}.jpg"
        save_image(crop, image[top:bottom, left:right])
        crops.append(crop)
    if not detections:
        cv2.putText(annotated, "No license plate detected", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)
    for left, top, right, bottom in missed:
        cv2.rectangle(annotated, (int(left), int(top)), (int(right), int(bottom)), (0, 165, 255), 2)
        cv2.putText(annotated, "Unmatched label", (int(left), max(16, int(top) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2, cv2.LINE_AA)
    output = prediction_dir / f"{stem}_annotated.jpg"
    save_image(output, annotated)
    return output, crops


def box_iou(first, second):
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    overlap = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return overlap / (first_area + second_area - overlap)


def compare_to_labels(path, shape, detections):
    height, width = shape[:2]
    label = path.parent.parent / "labels" / f"{path.stem}.txt"
    remaining = []
    for line in label.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            _, x, y, w, h = map(float, line.split())
            remaining.append(((x - w / 2) * width, (y - h / 2) * height,
                              (x + w / 2) * width, (y + h / 2) * height))
    unmatched = 0
    # Give higher-confidence predictions first choice and use each label once.
    for prediction in sorted(detections, key=lambda box: box[4], reverse=True):
        nearest = max(remaining, key=lambda box: box_iou(prediction, box), default=None)
        if nearest is not None and box_iou(prediction, nearest) >= 0.50:
            remaining.remove(nearest)
        else:
            unmatched += 1
    return remaining, unmatched


def run_samples(model, confidence):
    import yaml

    paths = test_images(yaml.safe_load(DATA.read_text(encoding="utf-8")))
    selected = representative_sample(paths[0].parent, 10, random.Random(42))
    extra_pool = representative_sample(paths[0].parent, 24, random.Random(42))
    folder = f"test_samples_conf_{confidence:g}"
    predictions, crop_dir = PREDICTIONS / folder, CROPS / folder
    rows = []
    examples = 0
    started = perf_counter()
    for path in selected + [image for image in extra_pool if image not in selected]:
        extra = path not in selected
        if extra and examples >= 2:
            break
        image = read_image(path)
        detections = detect_plates(model, image, confidence)
        missed, unmatched = compare_to_labels(path, image.shape, detections)
        if extra and not (missed or unmatched):
            continue
        output, crops = save_detections(image, f"sample_{len(rows) + 1:02d}", detections,
                                        predictions, crop_dir, missed)
        examples += bool(missed or unmatched)
        rows.append((output.name, path.relative_to(ROOT).as_posix(), "extra_example" if extra else "seeded",
                     len(detections), len(detections) - unmatched, len(missed), unmatched,
                     " ".join(f"{box[4]:.3f}" for box in detections), len(crops)))
    report = predictions / "sample_results.csv"
    with report.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("annotated_image", "source", "selection", "detections", "matched", "missed_labels",
                         "unmatched_predictions", "confidences", "crops"))
        writer.writerows(rows)
    elapsed = perf_counter() - started
    print(f"Saved {len(rows)} annotated images and {sum(row[-1] for row in rows)} crops in {elapsed:.2f}s.")
    print(f"Sample report: {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("image", type=Path, nargs="?", help="Input image path")
    inputs.add_argument("--samples", action="store_true", help="Save representative held-out examples")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum detection confidence (default 0.25)")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    setup_local_caches()
    from ultralytics import YOLO

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)
    model = YOLO(str(MODEL_PATH))
    if args.samples:
        run_samples(model, args.conf)
        return
    image = read_image(args.image)
    detections = detect_plates(model, image, args.conf)
    stem = args.image.stem
    # Keep each invocation's outputs together, including runs with no detections.
    number = 1
    while (PREDICTIONS / f"{stem}_annotated.jpg").exists():
        number += 1
        stem = f"{args.image.stem}_{number}"
    output, crops = save_detections(image, stem, detections)
    for index, (left, top, right, bottom, score) in enumerate(detections, 1):
        print(f"Plate {index}: box {(left, top, right, bottom)}, confidence {score:.3f}, crop {crops[index - 1]}")
    if not detections:
        print("No license plate detected.")
    print(f"Annotated image: {output}")


if __name__ == "__main__":
    main()
