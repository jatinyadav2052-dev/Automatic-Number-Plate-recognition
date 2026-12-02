# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Build and verify the Phase 2B dataset from the saved review decisions."""

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "Dataset/processed/detection"
CLEAN = ROOT / "Dataset/processed/detection_clean"
AUDIT = ROOT / "output/phase2"
REPORTS = ROOT / "output/phase2b"
SAVED_REVIEW = ROOT / "docs/training_review"
TEMP = ROOT / "output/install-temp"
SPLITS = ("train", "valid", "test")
PRIORITY = ("test", "valid", "train")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def read_csv(folder, name):
    path = folder / name
    if not path.is_file():
        path = SAVED_REVIEW / name
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name, columns, rows):
    with (REPORTS / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def split_of(path):
    return Path(path).parent.parent.name


def label_for(image):
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def read_boxes(label):
    boxes = []
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"{label}:{number} must contain class 0 and four coordinates")
        x, y, width, height = map(float, fields[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label}:{number} has invalid normalized coordinates")
        sides = (x - width / 2, y - height / 2, 1 - x - width / 2, 1 - y - height / 2)
        if min(sides) < -0.00001:  # Allow small rounding differences at the edge.
            raise ValueError(f"{label}:{number} extends outside the image")
        box = (x, y, width, height)
        if box in boxes:
            raise ValueError(f"{label}:{number} repeats a bounding box")
        boxes.append(box)
    return sorted(boxes)


def list_images(dataset, split):
    images = sorted(path for path in (dataset / split / "images").iterdir() if path.is_file())
    labels = set((dataset / split / "labels").iterdir())
    expected_labels = {label_for(image) for image in images}
    if (
        any(image.suffix.lower() not in IMAGE_TYPES for image in images)
        or len(expected_labels) != len(images)
        or labels != expected_labels
        or any(not path.is_file() for path in labels)
    ):
        raise ValueError(f"Image-label pairing failed for {dataset.name}/{split}")
    return images


def read_plan():
    paths = {
        path.relative_to(ROOT).as_posix(): path
        for split in SPLITS for path in list_images(ORIGINAL, split)
    }
    excluded = {
        row["path"]: row["reason"]
        for row in read_csv(REPORTS, "annotation_review.csv") if row["decision"] == "exclude"
    }
    if not excluded.keys() <= paths.keys():
        raise ValueError("Annotation exclusions contain an unknown image")
    related = defaultdict(set)
    protected = set()

    def connect(first, second):
        if first not in paths or second not in paths:
            raise ValueError(f"Review contains an unknown image: {first}, {second}")
        related[first].add(second)
        related[second].add(first)

    duplicate_groups = defaultdict(set)
    source_families = defaultdict(list)
    for row in read_csv(AUDIT, "detection_duplicate_groups.csv"):
        if row["check"] == "pixel_hash":
            duplicate_groups[row["group"]].add(row["path"])
        if row["check"] == "source_family":
            source_families[row["group"]].append(row["path"])

    exact = read_csv(REPORTS, "exact_copy_review.csv")
    if set(duplicate_groups) != {row["pixel_group"] for row in exact}:
        raise ValueError("Exact-copy decisions do not cover the original audit groups")
    for row in exact:
        first, second, retained = row["path_a"], row["path_b"], row["retained_path"]
        if {first, second} != duplicate_groups[row["pixel_group"]] or retained not in {first, second, ""}:
            raise ValueError(f"Invalid exact-copy review: {row}")
        # Check the original annotation counts before honoring the visual choice.
        for key, name in (("boxes_a", first), ("boxes_b", second)):
            if len(read_boxes(label_for(paths[name]))) != int(row[key]):
                raise ValueError(f"Reviewed annotation count changed: {name}")
            if name != retained:
                excluded.setdefault(name, "redundant_pixel_identical_copy")
        if retained in excluded:
            raise ValueError(f"Exact-copy selection was also excluded: {retained}")
        connect(first, second)
        protected.update((first, second))

    families = read_csv(REPORTS, "source_family_review.csv")
    if set(source_families) != {row["source_family"] for row in families}:
        raise ValueError("Source-family decisions do not cover the audit groups")
    for row in families:
        members = sorted(source_families[row["source_family"]])
        if row["decision"] != "confirmed_variant" or len(members) != int(row["members"]):
            raise ValueError(f"Invalid family review: {row}")
        for member in members[1:]:
            connect(members[0], member)

    near = read_csv(REPORTS, "visual_pair_review.csv")
    candidates = read_csv(AUDIT, "detection_near_duplicate_pairs.csv")
    if [(r["path_a"], r["path_b"], r["different_bits"]) for r in near] != [
        (r["path_a"], r["path_b"], r["different_bits"]) for r in candidates
    ]:
        raise ValueError("Visual-pair decisions do not cover the original candidates in audit order")
    for row in near:
        if row["decision"] in {"confirmed_variant", "confirmed_related_capture"}:
            connect(row["path_a"], row["path_b"])

    for name in ("rotation_review.csv", "additional_family_links.csv"):
        for row in read_csv(REPORTS, name):
            connect(row["path_a"], row["path_b"])
    return paths, excluded, related, protected, near


def related_groups(paths, links):
    # Follow every confirmed link so chains of variants stay together too.
    remaining = set(paths)
    for start in sorted(paths):
        if start not in remaining:
            continue
        group = []
        stack = [start]
        remaining.remove(start)
        while stack:
            current = stack.pop()
            group.append(current)
            for neighbor in links.get(current, ()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        yield sorted(group)


def plan_splits(paths, excluded, links, protected):
    assignments = {}
    totals = Counter()
    pending = []

    def place(members, split):
        for member in members:
            assignments[member] = split
        totals[split] += len(members)

    for group in related_groups(paths, links):
        keep = [path for path in group if path not in excluded]
        if not keep:
            continue
        original_splits = {split_of(path) for path in group}
        held_out = next(split for split in PRIORITY if split in original_splits)
        if len(original_splits) == 1 or "train" not in original_splits or protected.intersection(group):
            place(keep, held_out)
        else:
            pending.append((keep, Counter(split_of(path) for path in keep)))

    # Prefer groups already mostly in the holdout. Limit how much each holdout grows.
    size = len(paths) - len(excluded)
    for split, share in (("test", 0.12), ("valid", 0.22)):
        pending.sort(key=lambda item: (-item[1][split] / len(item[0]), -item[1][split], item[0][0]))
        leftovers = []
        for members, original in pending:
            if original[split] and totals[split] + len(members) <= round(size * share):
                place(members, split)
            else:
                leftovers.append((members, original))
        pending = leftovers
    for members, _ in pending:
        place(members, "train")
    return assignments


def destination_name(source, split):
    return (Path(split) / "images" / Path(source).name).as_posix()


def dataset_yaml():
    return (
        "# Phase 2B cleaned Roboflow v1 dataset. See README.md for the review.\n"
        "train: train/images\nval: valid/images\ntest: test/images\n\nnames:\n  0: license_plate\n"
    )


def validate(dataset, assignments, links):
    config = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    # The YAML's folder determines the root, including when opening an older copy.
    config.pop("path", None)
    if config != yaml.safe_load(dataset_yaml()):
        raise ValueError("data.yaml must use the cleaned dataset paths and license_plate class")
    checks = {}
    pixel_splits = defaultdict(Counter)
    for split in SPLITS:
        expected = {destination_name(path, split) for path, target in assignments.items() if target == split}
        images = list_images(dataset, split)
        if {image.relative_to(dataset).as_posix() for image in images} != expected:
            raise ValueError(f"Files in {split} do not match the cleaning plan")
        box_count, empty_labels = 0, 0
        for path in images:
            with Image.open(path) as image:
                pixels = image.convert("RGB")
                digest = sha256(f"{pixels.width}x{pixels.height}:".encode())
                digest.update(pixels.tobytes())
            pixel_splits[digest.hexdigest()][split] += 1
            boxes = read_boxes(label_for(path))
            box_count += len(boxes)
            empty_labels += not boxes
        checks[split] = {"images": len(images), "boxes": box_count, "empty_labels": empty_labels}
        print(f"Validated {split}: {len(images):,} images, {box_count:,} boxes.", flush=True)

    exact_groups = sum(len(splits) > 1 for splits in pixel_splits.values())
    all_exact_groups = sum(sum(splits.values()) > 1 for splits in pixel_splits.values())
    linked_pairs = sum(
        path < neighbor and assignments[path] != assignments[neighbor]
        for path, neighbors in links.items() if path in assignments
        for neighbor in neighbors if neighbor in assignments
    )
    related_across_splits = sum(
        len({assignments[path] for path in group if path in assignments}) > 1
        for group in related_groups(assignments.keys() | links.keys(), links)
    )
    if all_exact_groups or related_across_splits:
        raise ValueError(f"Overlap remains: {all_exact_groups} pixel groups, {related_across_splits} related groups")
    return {
        "splits": checks,
        "remaining_pixel_identical_groups": all_exact_groups,
        "exact_cross_split_groups": exact_groups,
        "confirmed_cross_split_links": linked_pairs,
        "confirmed_cross_split_related_groups": related_across_splits,
    }


def build(paths, assignments, links):
    if CLEAN.exists() or CLEAN.is_symlink():
        raise FileExistsError(f"{CLEAN} already exists. Use --validate to verify the previous build.")
    if TEMP.resolve() != TEMP or CLEAN.parent.resolve() != CLEAN.parent:
        raise ValueError("Use normal workspace folders for dataset output")
    with TemporaryDirectory(prefix="phase2b-", dir=TEMP) as temporary:
        stage = Path(temporary).resolve() / "detection_clean"
        if stage.parent.parent != TEMP or not stage.is_relative_to(ROOT):
            raise ValueError("Staging folder must be in the workspace")
        for split in SPLITS:
            (stage / split / "images").mkdir(parents=True)
            (stage / split / "labels").mkdir(parents=True)
        for name, split in assignments.items():
            source = paths[name]
            image = stage / destination_name(name, split)
            if image.exists() or label_for(image).exists():
                raise ValueError(f"Two files would use the same destination: {image}")
            shutil.copyfile(source, image)
            shutil.copyfile(label_for(source), label_for(image))
        for name in ("README.dataset.txt", "README.roboflow.txt"):
            shutil.copyfile(ORIGINAL / name, stage / name)
        (stage / "data.yaml").write_text(dataset_yaml(), encoding="utf-8")
        results = validate(stage, assignments, links)
        if CLEAN.resolve() != CLEAN or stage.resolve() != stage:
            raise ValueError("Dataset move escaped the approved folder")
        stage.rename(CLEAN)
    return results


def save_reports(paths, excluded, assignments, near, results):
    manifest = []
    for path in sorted(paths):
        split = assignments.get(path, "")
        reason = excluded.get(path, "")
        status = "excluded" if reason else "stayed" if split_of(path) == split else "moved"
        clean_path = destination_name(path, split) if split else ""
        manifest.append((path, split_of(path), split, status, reason, clean_path))
    write_csv("image_manifest.csv", ("source_path", "original_split", "clean_split", "status", "reason", "path_in_clean_dataset"), manifest)

    before = Counter(split_of(path) for path in paths)
    after = Counter(assignments.values())
    removed = Counter(split_of(path) for path in excluded)
    rows = []
    for split in SPLITS:
        moved_out = sum(old == split and status == "moved" for _, old, _, status, _, _ in manifest)
        moved_in = sum(new == split and status == "moved" for _, _, new, status, _, _ in manifest)
        rows.append((split, before[split], after[split], removed[split], moved_out, moved_in, round(100 * after[split] / sum(after.values()), 2)))
    write_csv("split_counts.csv", ("split", "original_images", "clean_images", "excluded", "moved_out", "moved_in", "clean_share_pct"), rows)
    write_csv("exclusion_counts.csv", ("reason", "images"), sorted(Counter(excluded.values()).items()))

    doubtful = []
    for row in near:
        if row["decision"] != "uncertain":
            continue
        first = assignments.get(row["path_a"], "")
        second = assignments.get(row["path_b"], "")
        doubtful.append((row["pair_id"], row["path_a"], row["path_b"], first, second, bool(first and second and first != second), row["evidence"]))
    write_csv("uncertain_pairs.csv", ("pair_id", "path_a", "path_b", "clean_split_a", "clean_split_b", "spans_clean_splits", "evidence"), doubtful)
    results["visual_review_decisions"] = dict(Counter(row["decision"] for row in near))
    results["uncertain_cross_split_pairs"] = sum(row[5] for row in doubtful)
    results["excluded_images"] = len(excluded)
    (REPORTS / "validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Clean split totals: {dict(after)}. Excluded: {len(excluded)}. Uncertain cross-split pairs: {results['uncertain_cross_split_pairs']}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Check the existing cleaned dataset")
    args = parser.parse_args()
    paths, excluded, links, protected, near = read_plan()
    assignments = plan_splits(paths, excluded, links, protected)
    if args.validate:
        results = validate(CLEAN, assignments, links)
    else:
        results = build(paths, assignments, links)
    save_reports(paths, excluded, assignments, near, results)


if __name__ == "__main__":
    main()
