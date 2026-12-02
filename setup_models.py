# SPDX-FileCopyrightText: 2026 Jatin Yadav
# SPDX-License-Identifier: AGPL-3.0-only

"""Verify or download the model weights used by this project."""

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


MODELS = Path(__file__).resolve().parent / "models"
EASYOCR_RELEASES = "https://github.com/JaidedAI/EasyOCR/releases/download/"
# These SHA-256 values identify the EasyOCR v1.7.2 weights verified against JaidedAI's MD5 list.
OCR_MODELS = (
    ("craft_mlt_25k.pth", EASYOCR_RELEASES + "pre-v1.1.6/craft_mlt_25k.zip",
     "4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17"),
    ("english_g2.pth", EASYOCR_RELEASES + "v1.3/english_g2.zip",
     "e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8"),
)
DETECTOR_SHA256 = "378b50e28624cf2648768653225018bfc5ff0b0152aea7c0fc1bf27d264467b6"
YOLOV8N_URL = "https://huggingface.co/Ultralytics/YOLOv8/resolve/8a9e1a55f987a77f9966c2ac3f80aa8aa37b3c1a/yolov8n.pt"
YOLOV8N_SHA256 = "31e20dde3def09e2cf938c7be6fe23d9150bbbe503982af13345706515f2ef95"


def verify(path, expected):
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Expected {expected}, got {actual}.")


def ensure_model(path, url, expected, *, zipped=False):
    if path.exists():
        try:
            verify(path, expected)
        except ValueError as error:
            raise ValueError(f"{error} Move the existing file aside and run setup again.") from error
        print(f"Verified existing {path.relative_to(MODELS.parent)}", flush=True)
        return

    if not url:
        raise ValueError("The trained detector is missing. Copy a trusted license_plate_detector.pt "
                         "into models/ or set ANPR_DETECTOR_URL to its authorized direct download URL. See README.md.")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError(f"Provide a direct HTTPS download URL for {path.name}.")

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} ...", flush=True)
    # Stage the download beside the destination and only publish a verified file.
    with TemporaryDirectory(prefix=".anpr-model-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        download = Path(directory) / "download.zip" if zipped else staged
        request = Request(url, headers={"User-Agent": "ANPR-model-setup"})
        with urlopen(request, timeout=60) as response, download.open("wb") as file:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError(f"The download for {path.name} redirected away from HTTPS.")
            shutil.copyfileobj(response, file)
        if zipped:
            with ZipFile(download) as archive, archive.open(path.name) as source, staged.open("wb") as file:
                shutil.copyfileobj(source, file)
        verify(staged, expected)
        # A concurrent setup may already have installed the same file on Windows.
        try:
            staged.rename(path)
        except FileExistsError:
            verify(path, expected)
    print(f"Ready {path.relative_to(MODELS.parent)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="store_true", help="Set up only the official YOLOv8n starter weights")
    args = parser.parse_args()
    try:
        if args.training:
            ensure_model(MODELS / "yolov8n.pt", YOLOV8N_URL, YOLOV8N_SHA256)
        else:
            ensure_model(MODELS / "license_plate_detector.pt", os.environ.get("ANPR_DETECTOR_URL"), DETECTOR_SHA256)
            ocr_dir = MODELS / "easyocr" / "model"
            for name, url, expected in OCR_MODELS:
                ensure_model(ocr_dir / name, url, expected, zipped=True)
    except (OSError, ValueError, BadZipFile, KeyError) as error:
        print(f"Model setup failed. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
