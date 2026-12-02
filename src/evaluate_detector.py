# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Evaluate the Phase 3 checkpoint on the full held-out test split."""

import argparse
import csv
import filecmp
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__:
    from .train_detector import DATA, ROOT, copy_pairs, setup_local_caches
else:
    from train_detector import DATA, ROOT, copy_pairs, setup_local_caches


MODEL_PATH = ROOT / "models" / "license_plate_detector.pt"
EVALUATION_DIR = ROOT / "output" / "evaluation"
EXPECTED_TEST_IMAGES = 1203


def test_images(config):
    images = (DATA.parent / config["test"]).resolve(strict=True)
    if images != DATA.parent / "test" / "images":
        raise ValueError("Expected the complete cleaned test split.")
    paths = sorted(path for path in images.iterdir() if path.is_file())
    if len(paths) != EXPECTED_TEST_IMAGES:
        raise ValueError(f"Expected {EXPECTED_TEST_IMAGES} test images, found {len(paths)}.")
    return paths


def save_results(metrics, evaluated, duration, config, weights):
    run = Path(metrics.save_dir)
    best = ROOT / "output/runs/yolov8n_small/weights/best.pt"
    checkpoint = weights
    if weights == MODEL_PATH and best.is_file() and filecmp.cmp(weights, best, shallow=False):
        checkpoint = best
    prior = checkpoint.parent.parent / "training_summary.json"
    validation = None
    if checkpoint.name == "best.pt" and checkpoint.parent.name == "weights" and prior.is_file():
        validation = json.loads(prior.read_text(encoding="utf-8"))["validation_of_best"]
    test = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }
    report = {
        "checkpoint": (weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights).as_posix(),
        "dataset": DATA.relative_to(ROOT).as_posix(),
        "split": "test",
        "images": evaluated,
        "annotated_plates": int(metrics.nt_per_class.sum()),
        "settings": config,
        "evaluation_seconds": round(duration, 2),
        "test": test,
        "phase3_validation": validation,
    }
    if validation is not None:
        report["difference_percentage_points"] = {key: round(100 * (score - validation[key]), 4) for key, score in test.items()}
        with (run / "validation_vs_test.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("metric", "validation_percent", "test_percent", "test_minus_validation_pp"))
            for key, score in test.items():
                writer.writerow((key, f"{100 * validation[key]:.2f}", f"{100 * score:.2f}",
                                 f"{100 * (score - validation[key]):+.2f}"))
    (run / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (run / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        classes = ["license_plate", "background"]
        writer.writerow(("predicted / actual", *classes))
        for label, row in zip(classes, metrics.confusion_matrix.matrix):
            writer.writerow((label, *[int(value) for value in row]))
    print(json.dumps(report, indent=2))
    print(f"Reports saved in {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=MODEL_PATH, help="Checkpoint to evaluate")
    weights = parser.parse_args().weights.resolve()
    setup_local_caches()
    import torch
    import yaml
    from ultralytics import YOLO

    config = yaml.safe_load(DATA.read_text(encoding="utf-8"))
    paths = test_images(config)
    if config["names"] != {0: "license_plate"} or not weights.is_file():
        raise ValueError("The cleaned class and trained checkpoint are required.")
    device = 0 if torch.cuda.is_available() else "cpu"
    settings = {"imgsz": 416, "batch": 4, "device": device, "workers": 2, "conf": 0.001}
    model = YOLO(str(weights))
    evaluated = []
    model.add_callback("on_val_end", lambda validator: evaluated.append(validator.seen))

    # Ultralytics builds a label cache. A temporary copy keeps it out of the source dataset.
    temp = ROOT / "output" / "install-temp"
    with TemporaryDirectory(dir=temp, prefix="anpr-eval-") as directory:
        stage = Path(directory).resolve()
        if stage.parent != temp.resolve() or not stage.is_relative_to(ROOT):
            raise ValueError("Evaluation staging must stay inside the workspace.")
        copy_pairs(paths, stage / "test")
        config["path"] = DATA.parent.as_posix()
        config["test"] = (stage / "test" / "images").as_posix()
        evaluation_yaml = stage / "data.yaml"
        evaluation_yaml.write_text(yaml.safe_dump(config), encoding="utf-8")
        started = perf_counter()
        metrics = model.val(
            data=str(evaluation_yaml), split="test", plots=True,
            project=str(EVALUATION_DIR), name="test", **settings,
        )
        duration = perf_counter() - started
    if evaluated != [EXPECTED_TEST_IMAGES]:
        raise RuntimeError(f"Evaluation processed {evaluated}, expected all {EXPECTED_TEST_IMAGES} test images.")
    save_results(metrics, evaluated[0], duration, settings, weights)


if __name__ == "__main__":
    main()
