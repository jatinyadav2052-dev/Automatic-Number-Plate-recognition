# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Read characters from a plate crop or from plates detected in a full image."""

import argparse
import csv
import json
import re
from pathlib import Path

import cv2

if __package__:
    from .detect_plate import MODEL_PATH, ROOT, detect_plates, inference_device, read_image, save_image
    from .train_detector import setup_local_caches
else:
    from detect_plate import MODEL_PATH, ROOT, detect_plates, inference_device, read_image, save_image
    from train_detector import setup_local_caches


MODEL_DIR = ROOT / "models" / "easyocr" / "model"
OUTPUT = ROOT / "output" / "ocr"
OCR_REVIEW = ROOT / "Dataset/processed/ocr/ocr_evaluation.csv"
# Let the recognizer read separators, then discard them during normalization.
PLATE_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 .-"


def make_reader(gpu=None):
    setup_local_caches()
    import easyocr

    if gpu is None:
        gpu = inference_device() != "cpu"
    return easyocr.Reader(
        ["en"], gpu=gpu, model_storage_directory=str(MODEL_DIR),
        user_network_directory=str(ROOT / "output/cache/easyocr/user_network"),
        download_enabled=False, verbose=False,
    )


def normalize_text(text):
    """Use the same format for predictions and verified review text."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def preprocess_plate(plate):
    """Make small, unevenly lit plate characters easier to see."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height < 96:
        gray = cv2.resize(gray, (round(width * 96 / height), 96), interpolation=cv2.INTER_CUBIC)
    # Local contrast helps when one part of the plate is darker than another.
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.copyMakeBorder(contrast, 6, 6, 6, 6, cv2.BORDER_REPLICATE)


def combine_text(results):
    pieces = []
    for box, raw_text, confidence in results:
        text = normalize_text(raw_text)
        if text:
            xs, ys = zip(*box)
            pieces.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), text, float(confidence)))
    rows = []
    # Read the upper row first. Fragments with similar vertical centers share a row.
    for piece in sorted(pieces):
        if not rows or piece[0] - rows[-1][0][0] > rows[-1][0][2] / 2:
            rows.append([])
        rows[-1].append(piece)
    ordered = [piece for row in rows for piece in sorted(row, key=lambda item: item[1])]
    text = "".join(piece[3] for piece in ordered)
    confidence = sum(piece[4] for piece in ordered) / len(ordered) if ordered else None
    return text, confidence


def recognize_plate(reader, crop):
    prepared = preprocess_plate(crop)
    results = reader.readtext(prepared, allowlist=PLATE_CHARACTERS, detail=1, paragraph=False)
    text, confidence = combine_text(results)
    return prepared, text, confidence


def recognize_image(model, reader, image, confidence=0.25, device=None):
    plates = []
    for box in detect_plates(model, image, confidence, device):
        left, top, right, bottom, _ = box
        crop = image[top:bottom, left:right]
        prepared, text, score = recognize_plate(reader, crop)
        plates.append((box, crop, prepared, text, score))
    return plates


def new_result_folder(stem):
    folder = OUTPUT / stem
    number = 1
    while folder.exists():
        number += 1
        folder = OUTPUT / f"{stem}_{number}"
    folder.mkdir(parents=True)
    return folder


def annotate_image(image, plates):
    annotated = image.copy()
    for box, _, _, text, _ in plates:
        left, top, right, bottom, _ = box
        cv2.rectangle(annotated, (left, top), (right - 1, bottom - 1), (0, 255, 0), 2)
        cv2.putText(annotated, text or "Unreadable plate", (left, max(16, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    if not plates:
        cv2.putText(annotated, "No license plate detected", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2, cv2.LINE_AA)
    return annotated


def save_plate_results(folder, plates, image=None):
    with (folder / "plates.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("plate", "left", "top", "right", "bottom", "detection_confidence",
                         "text", "ocr_confidence", "original_crop", "processed_crop"))
        for index, (box, crop, prepared, text, score) in enumerate(plates, 1):
            original_name = f"plate_{index:02d}_original.jpg"
            processed_name = f"plate_{index:02d}_processed.jpg"
            save_image(folder / original_name, crop)
            save_image(folder / processed_name, prepared)
            coordinates = (*box[:4], f"{box[4]:.4f}") if box else ("", "", "", "", "")
            confidence = "" if score is None else f"{score:.4f}"
            writer.writerow((index, *coordinates, text, confidence, original_name, processed_name))
            print(f"Plate {index} {text or '(text unreadable)'} | OCR confidence {confidence or 'unavailable'}")
    if image is not None:
        if not plates:
            print("No license plate detected.")
        save_image(folder / "annotated.jpg", annotate_image(image, plates))
    print(f"Saved results in {folder}")


def evaluate_verified(gpu):
    with OCR_REVIEW.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    verified = [row for row in rows if row["verification_status"] == "verified" and normalize_text(row["verified_text"])]
    folder = new_result_folder("evaluation")
    reader = make_reader(gpu) if verified else None
    matches = 0
    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image_path", "verified_text", "predicted_text", "ocr_confidence", "exact_match"))
        for row in verified:
            expected = normalize_text(row["verified_text"])
            _, predicted, score = recognize_plate(reader, read_image(ROOT / row["image_path"]))
            correct = expected == predicted
            matches += correct
            writer.writerow((row["image_path"], expected, predicted, score, correct))
    report = {
        "review_records": len(rows),
        "scored": len(verified),
        "exact_matches": matches,
        "exact_match_accuracy": matches / len(verified) if verified else None,
    }
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Exact-match accuracy: {matches / len(verified):.2%}" if verified else "No verified transcriptions are available to score.")
    print(f"Saved evaluation in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("image", type=Path, nargs="?", help="Full image or plate crop")
    mode.add_argument("--evaluate", action="store_true", help="Score verified OCR review rows")
    parser.add_argument("--crop", action="store_true", help="Read an already cropped plate")
    parser.add_argument("--conf", type=float, default=0.25, help="Plate detection confidence cutoff")
    parser.add_argument("--cpu", action="store_true", help="Run on CPU")
    args = parser.parse_args()
    if args.evaluate and args.crop:
        parser.error("--crop requires an image path")
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")

    setup_local_caches()
    device = "cpu" if args.cpu else inference_device()
    use_gpu = device != "cpu"
    if args.evaluate:
        evaluate_verified(use_gpu)
        return
    image = read_image(args.image)
    reader = make_reader(use_gpu)
    if args.crop:
        prepared, text, score = recognize_plate(reader, image)
        save_plate_results(new_result_folder(args.image.stem), [(None, image, prepared, text, score)])
        return

    from ultralytics import YOLO

    model = YOLO(str(MODEL_PATH))
    plates = recognize_image(model, reader, image, args.conf, device)
    save_plate_results(new_result_folder(args.image.stem), plates, image)


if __name__ == "__main__":
    main()
