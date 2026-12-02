# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Build the lightweight subset and fine-tune the project's YOLOv8n detector."""

import argparse
import csv
import json
import os
import random
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset" / "processed" / "detection_clean" / "data.yaml"
SMALL_DATA = DATA.parent.parent / "detection_small" / "data.yaml"
PRETRAINED = ROOT / "models" / "yolov8n.pt"
INSTALLED_MODEL = ROOT / "models" / "license_plate_detector.pt"
RUNS = ROOT / "output" / "runs"
BASELINE_NAME = "yolov8n_small"


def setup_local_caches():
    # Set these before importing PyTorch or Ultralytics, including in Windows workers.
    cache = ROOT / "output" / "cache"
    temp = ROOT / "output" / "install-temp"
    paths = {
        "TEMP": temp,
        "TMP": temp,
        "YOLO_CONFIG_DIR": cache,
        "MPLCONFIGDIR": cache / "matplotlib",
        "CUDA_CACHE_PATH": cache / "cuda",
        "TORCH_HOME": cache / "torch",
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["YOLO_OFFLINE"] = "1"
    # Use the Windows Arial font for plots and annotated images.
    font = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf"
    local_font = cache / "Ultralytics" / "Arial.ttf"
    if font.is_file() and not local_font.exists():
        local_font.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(font, local_font)


def copy_pairs(selected, target):
    (target / "images").mkdir(parents=True, exist_ok=True)
    (target / "labels").mkdir(exist_ok=True)
    for image in selected:
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        shutil.copyfile(image, target / "images" / image.name)
        shutil.copyfile(label, target / "labels" / label.name)


def write_subset_yaml(file):
    file.write_text(
        "train: train/images\nval: valid/images\nnames:\n  0: license_plate\n",
        encoding="utf-8",
    )


def make_smoke_dataset(config):
    smoke = ROOT / "output" / "phase3" / "smoke_dataset"
    sample = random.Random(42)
    for key, count in (("train", 160), ("val", 64)):
        images = DATA.parent / config[key]
        selected = sample.sample(sorted(p for p in images.iterdir() if p.is_file()), count)
        copy_pairs(selected, smoke / images.parent.name)
    # A small copy keeps Ultralytics' smoke-test label cache separate.
    smoke_yaml = smoke / "data.yaml"
    write_subset_yaml(smoke_yaml)
    return smoke_yaml


def representative_sample(images, count, rng):
    groups = {}
    paths = sorted(path for path in images.iterdir() if path.is_file())
    for image in paths:
        name = image.stem.split(".rf.", 1)[0].lower()
        # These filename families roughly distinguish recurring capture settings.
        scene = next((family for family in ("carlongplate", "xemay", "quandoi", "ngoaigiao", "pic_", "cars")
                      if family in name), "other")
        label = images.parent / "labels" / f"{image.stem}.txt"
        boxes = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        area = max((float(box[3]) * float(box[4]) for box in boxes), default=0)
        size = "negative" if area == 0 else "small" if area < 0.01 else "medium" if area < 0.05 else "large"
        groups.setdefault((scene, size), []).append(image)

    # Take a proportional share of each group and give spare places to the largest remainders.
    shares = {key: divmod(count * len(group), len(paths)) for key, group in groups.items()}
    spare = count - sum(whole for whole, _ in shares.values())
    extra = set(sorted(groups, key=lambda key: (-shares[key][1], key))[:spare])
    return [
        path for key in sorted(groups)
        for path in rng.sample(groups[key], shares[key][0] + (key in extra))
    ]


def make_small_dataset(config):
    target = SMALL_DATA.parent
    if target.exists() or target.resolve() != target:
        raise FileExistsError(f"Use the existing subset at {target}.")
    selections = []
    rng = random.Random(42)
    with TemporaryDirectory(prefix="anpr-subset-", dir=ROOT / "output/install-temp") as temporary:
        stage = Path(temporary).resolve()
        if stage.parent != ROOT / "output/install-temp":
            raise ValueError("Subset staging must stay inside the project workspace.")
        dataset = stage / target.name
        for key, count in (("train", 1000), ("val", 200)):
            images = DATA.parent / config[key]
            selected = representative_sample(images, count, rng)
            copy_pairs(selected, dataset / images.parent.name)
            selections.extend((images.parent.name, path.relative_to(ROOT).as_posix()) for path in selected)
        write_subset_yaml(dataset / "data.yaml")
        with (dataset / "selection.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("split", "cleaned_image_path"))
            writer.writerows(selections)
        dataset.rename(target)
    print(f"Saved 1,000 training and 200 validation pairs to {target}")


def read_dataset_config(path, yaml):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if config["names"] != {0: "license_plate"}:
        raise ValueError(f"Expected the single-class config at {path}.")
    for key in ("train", "val"):
        images = (path.parent / config[key]).resolve(strict=True)
        if not images.is_relative_to(path.parent) or not images.is_dir():
            raise ValueError(f"Unexpected dataset path for {key}: {images}")
    return config


def training_dataset_file(path, config, yaml):
    # Ultralytics uses the YAML's folder by default. Rebase an older file after a move.
    if not config.get("path") or Path(config["path"]).resolve() == path.parent:
        return path
    portable = ROOT / "output/phase3/dataset_configs" / f"{path.parent.name}.yaml"
    portable.parent.mkdir(parents=True, exist_ok=True)
    portable.write_text(yaml.safe_dump({**config, "path": path.parent.as_posix()}), encoding="utf-8")
    return portable


def record_epoch_times(model, session_start, time_budget=None):
    times = {}

    def start(trainer):
        times[trainer.epoch] = perf_counter()

    def finish_training_batches(trainer):
        if trainer.epoch in times:
            times[trainer.epoch] = (times[trainer.epoch], perf_counter())

    def finish_epoch(trainer):
        if trainer.epoch not in times:
            return  # Ultralytics also fires this callback for its final best-model validation.
        started, batches_done = times.pop(trainer.epoch)
        path = Path(trainer.save_dir) / "epoch_times.csv"
        header = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            if header:
                writer.writerow(("epoch", "train_seconds", "validation_and_save_seconds"))
            writer.writerow((trainer.epoch + 1, round(batches_done - started, 3), round(perf_counter() - batches_done, 3)))
        if time_budget is not None:
            epoch_seconds = perf_counter() - started
            elapsed = perf_counter() - session_start
            remaining = trainer.epochs - (trainer.epoch + 1)
            projected = elapsed + remaining * epoch_seconds
            print(f"Epoch {trainer.epoch + 1} took {epoch_seconds:.1f}s. Estimated training session: {projected / 60:.1f} min.",
                  flush=True)
            # The checkpoint has been saved. Leave time for final best-model validation.
            if remaining > 0 and elapsed + epoch_seconds + 30 > time_budget:
                print("Stopping at this completed epoch to stay near the 20-minute training budget.", flush=True)
                trainer.stop = True

    model.add_callback("on_train_epoch_start", start)
    model.add_callback("on_train_epoch_end", finish_training_batches)
    model.add_callback("on_fit_epoch_end", finish_epoch)


def save_summary(model, metrics, elapsed, torch, publish_checkpoint):
    run = Path(model.trainer.save_dir)
    with (run / "results.csv").open(encoding="utf-8", newline="") as file:
        epochs = {int(float(row["epoch"])) for row in csv.DictReader(file)}
    with (run / "epoch_times.csv").open(encoding="utf-8", newline="") as file:
        times = {int(row["epoch"]): row for row in csv.DictReader(file)}
    summary = {
        "completed_epochs": len(epochs),
        "session_seconds_including_setup_and_final_validation": round(elapsed, 2),
        "recorded_epoch_seconds": round(sum(
            float(row["train_seconds"]) + float(row["validation_and_save_seconds"])
            for row in times.values()
        ), 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved(0) / 2**20),
        "batch_size": model.trainer.batch_size,
        "amp_active": bool(model.trainer.amp),
        "validation_of_best": {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
        },
    }
    (run / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if publish_checkpoint and not INSTALLED_MODEL.exists():
        # Keep the original best checkpoint with its run and copy it for future inference.
        shutil.copyfile(run / "weights" / "best.pt", INSTALLED_MODEL)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("subset", "smoke", "baseline", "resume"))
    parser.add_argument("--batch", type=int, choices=(4, 2), help="Batch size for a fresh run (default 4)")
    parser.add_argument("--keep-installed-model", action="store_true",
                        help="Leave the app's detector in place and save the new weights in the training run only")
    args = parser.parse_args()
    if args.mode == "resume" and args.batch is not None:
        parser.error("Resume reuses the batch size saved in the baseline checkpoint.")

    setup_local_caches()
    import yaml
    if args.mode == "subset":
        make_small_dataset(read_dataset_config(DATA, yaml))
        return

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the active Python environment.")
    smoke = args.mode == "smoke"
    config = read_dataset_config(DATA if smoke else SMALL_DATA, yaml)
    batch = args.batch or 4
    baseline = RUNS / BASELINE_NAME
    checkpoint = baseline / "weights" / "last.pt" if args.mode == "resume" else PRETRAINED
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.mode == "baseline" and baseline.exists():
        raise FileExistsError("A baseline run already exists. Use resume for an interrupted run or use a separate clone.")
    if args.mode == "baseline" and not args.keep_installed_model and INSTALLED_MODEL.exists():
        raise FileExistsError("A detector already exists. Use --keep-installed-model to keep the new weights in the run only.")

    data_file = make_smoke_dataset(config) if smoke else training_dataset_file(SMALL_DATA, config, yaml)

    model = YOLO(str(checkpoint), task="detect")
    # Initialize the CUDA allocator before resetting its peak counters.
    torch.empty(1, device="cuda:0")
    torch.cuda.reset_peak_memory_stats(0)
    started = perf_counter()
    record_epoch_times(model, started, time_budget=None if smoke else 20 * 60)
    if args.mode == "resume":
        # An interrupted last.pt has optimizer and epoch state needed for a true resume.
        if model.ckpt.get("epoch", -1) < 0 or model.ckpt.get("optimizer") is None:
            raise ValueError("The baseline last.pt does not contain resumable optimizer and epoch state.")
        metrics = model.train(resume=True, data=str(data_file), device=0)
    else:
        metrics = model.train(
            data=str(data_file),
            epochs=2 if smoke else 5,
            imgsz=640 if smoke else 416,
            batch=batch,
            device=0,
            workers=2,
            patience=10,
            seed=42,
            optimizer="auto",
            amp=True,
            cache=False,
            plots=True,
            project=str(RUNS),
            name=f"yolov8n_smoke_b{batch}" if smoke else BASELINE_NAME,
            # Keep the usual mosaic augmentation available throughout the short run.
            close_mosaic=0,
        )
    elapsed = perf_counter() - started
    save_summary(model, metrics, elapsed, torch, publish_checkpoint=not smoke and not args.keep_installed_model)


if __name__ == "__main__":
    # Windows starts fresh Python processes for data workers.
    main()
