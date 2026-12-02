# Automatic Number Plate Recognition

B.Tech Computer Vision project using YOLOv8n to locate license plates, OpenCV to crop and process them, and EasyOCR to read their characters. A local Streamlit app lets you upload images and videos, review predictions, and export a CSV.

Original project code copyright © 2026 Jatin Yadav, licensed under the [GNU Affero General Public License v3.0](LICENSE). Model weights, datasets, and third-party software have their own terms. See [model and dataset redistribution](#model-and-dataset-redistribution).

## Run on Windows without training

You need an authorized copy of `license_plate_detector.pt` before running the app. Detector redistribution is pending, so obtain an authorized copy separately before installing the dependencies. The setup script obtains EasyOCR’s weights directly from their publisher.

### 1. Clone the project and create the Python environment

Install 64-bit Python 3.13 and Git for Windows. Open **PowerShell** and run the commands below from the folder where you want the project. If `py` or `git` is unavailable after installation, open a new PowerShell window. [Python downloads](https://www.python.org/downloads/windows/) · [Git for Windows](https://git-scm.com/install/windows)

```powershell
git clone https://github.com/jatinyadav2052-dev/Automatic-Number-Plate-recognition.git
cd Automatic-Number-Plate-recognition
py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python --version
```

If `py` is unavailable and `python --version` shows Python 3.13, run `python -m venv .venv` instead. With Anaconda you can also run `-m venv .venv` using its Python 3.13 `python.exe`. When moving a project to a different computer or folder, create a new `.venv` there. The commands use the project interpreter directly without activating it. If you open a new PowerShell session, return to the project folder and set `$python` again as shown above.

### 2. Install PyTorch and the other packages

Run one PyTorch command. Choose **CPU** if your laptop has no compatible NVIDIA GPU or you are unsure. [Official PyTorch install commands](https://pytorch.org/get-started/previous-versions/#v2141)

```powershell
& $python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

For a compatible **NVIDIA GPU**, use the CUDA 12.6 build. `nvidia-smi` shows your NVIDIA driver and GPU.

```powershell
& $python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Then run the commands below. `True` on the last line means the app can use CUDA. With `False`, the app uses the CPU automatically. First inference can take longer while the models load.

```powershell
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -c "import torch; print(torch.cuda.is_available())"
```

### 3. Verify or download the model weights

From PowerShell in the project folder, enter the full path to your authorized detector if the project does not already have it. An authorized link from the maintainer also works with the [optional download instructions](#optional-detector-download). Image and video inference only requires the model files.

```powershell
if (-not (Test-Path -LiteralPath '.\models\license_plate_detector.pt' -PathType Leaf)) {
    $detector = Read-Host 'Enter the full path to your authorized license_plate_detector.pt'
    New-Item -ItemType Directory -Path '.\models' -Force | Out-Null
    Copy-Item -LiteralPath $detector -Destination '.\models\license_plate_detector.pt' -ErrorAction Stop
}
& $python setup_models.py
```

Setup checks the detector’s SHA-256 first, then reuses valid EasyOCR weights and downloads missing CRAFT or English Gen2 weights from JaidedAI’s official releases into `models/easyocr/model/`. A checksum mismatch leaves the file in place for backup. Move that file aside before rerunning setup. If a download fails, download the files from the Model Hub in your browser, extract them into `models/easyocr/model/`, and rerun setup to check their hashes. [EasyOCR Model Hub](https://www.jaided.ai/easyocr/modelhub/) · [EasyOCR 1.7.2 model sources and MD5 values](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/easyocr/config.py)

### 4. Start the app

Double-click `run_app.bat` in File Explorer, or run it from PowerShell. Keep the console open. If the browser does not open, copy the local URL printed in the console. Upload a JPG, PNG, or MP4 and run detection. Press **Ctrl+C** in the console to stop the server.

```powershell
.\run_app.bat
```

[Windows portability verification](#windows-portability-verification)

### Optional detector download

Once redistribution is cleared, the maintainer can include `models/license_plate_detector.pt` directly in Git. The 6.47 MB file fits GitHub’s regular Git limits. A GitHub Release asset is also an option for checkouts that omit the detector. Include the applicable license, source and training references, and SHA-256 with the release. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [GitHub release instructions](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)

Friends with an authorized direct HTTPS link can run these commands from the project folder. The script consults the URL only when the detector is missing. For links that require sign-in, download in the browser and copy the checkpoint into `models/`.

```powershell
$env:ANPR_DETECTOR_URL = Read-Host 'Paste the direct detector download URL from the project owner'
& '.\.venv\Scripts\python.exe' setup_models.py
```

The expected SHA-256 for this checkpoint is `378b50e28624cf2648768653225018bfc5ff0b0152aea7c0fc1bf27d264467b6`. Check it with `Get-FileHash -Algorithm SHA256 models\license_plate_detector.pt`. Keep `ANPR_DETECTOR_URL` unset until a real, authorized URL is available. If you release new weights later, update the expected SHA-256 in `setup_models.py` and in the release notes together.

## Model and dataset redistribution

- **Trained YOLOv8n detector and official starter weights.** This detector was fine-tuned from Ultralytics YOLOv8n on the Roboflow v1 detection dataset. Ultralytics applies AGPL-3.0 by default to its fine-tuned models and publishes guidance on releasing the application’s corresponding source, training scripts, configurations, notices, and weights. Before distributing the custom detector, confirm the rights to release the project under AGPL-3.0, including any applicable obligations for training data, or confirm that an Ultralytics Enterprise agreement authorizes the planned distribution. Record the terms in the project’s licensing notices. The training setup obtains the official starter checkpoint directly from Ultralytics. [Ultralytics licensing](https://www.ultralytics.com/license) · [Ultralytics AGPL-3.0 guidance](https://docs.ultralytics.com/help/contributing/#how-to-comply-with-agpl-30) · [Official YOLOv8n model](https://huggingface.co/Ultralytics/YOLOv8/blob/main/yolov8n.pt)
- **EasyOCR CRAFT and English Gen2.** The EasyOCR repository is Apache-2.0. The official Model Hub authorizes downloading both weights directly. The sources checked here did not establish separate redistribution terms for both model binaries. Use the official downloads and confirm those terms with the rights holders before re-uploading either file. [EasyOCR repository license](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/LICENSE) · [Official Model Hub](https://www.jaided.ai/easyocr/modelhub/)
- **Roboflow detection data and Kaggle OCR data.** Both dataset publishers list CC BY 4.0. If you redistribute data, credit the creators, link to the source and license, and describe changes such as exclusions and split reassignment. Keep the Roboflow export’s attribution file and check the rights for its upstream images, plus any applicable privacy or third-party restrictions. Direct downloads from the publishers keep users on the original source pages. [Roboflow v1 export](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/1) · [Kaggle OCR dataset](https://www.kaggle.com/datasets/umar1103/final-licence) · [Kaggle license metadata](https://api.kaggle.com/v1/datasets/view/umar1103/final-licence) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

The release excludes all three inference weight files from new checkouts. The trained detector’s redistribution remains unconfirmed. The local detector can be reused, and setup fetches missing EasyOCR weights from their publisher. Earlier Git commits still contain the three weight files. [GitHub instructions for ignoring tracked files](https://docs.github.com/en/get-started/git-basics/ignoring-files)

## Problem and objectives

Finding and transcribing a number plate by hand takes time, especially in video. Plate size, angle, lighting, and motion can make the characters hard to read. This project aims to locate plates in vehicle photos and sampled video frames, read the visible characters, and present the evidence and model scores in an interface that is easy to demonstrate.

The project also evaluates localization on a held-out detection split and keeps OCR scoring tied to manually verified transcriptions. [Viva guide](docs/VIVA_GUIDE.md)

## Architecture

```text
Input image or sampled video frame
                ↓
         YOLOv8n detection
                ↓
        Number plate cropping
                ↓
        OpenCV preprocessing
                ↓
         EasyOCR recognition
                ↓
          Streamlit results
                ↓
             CSV download
```

| Technology | Use in this project |
| --- | --- |
| Python 3.13 | Runs the scripts, notebook, and app. |
| Ultralytics YOLOv8n and PyTorch | Locate plates and run the learned model. PyTorch uses CUDA when a compatible NVIDIA GPU is available. |
| OpenCV | Decodes media, crops plates, improves contrast, and draws annotations. |
| EasyOCR | Finds text regions with CRAFT and reads English letters and digits with English Gen2. |
| Streamlit and pandas | Build the local upload interface and format the results and CSV. |
| Pillow, NumPy, Matplotlib, and Jupyter | Support dataset inspection, analysis, and plotting. |

## Project folders

```text
ANPR/
├── app.py                      Streamlit entry point
├── run_app.bat                 Windows launcher
├── setup_models.py             Check and download model weights
├── src/                        Dataset cleaning, training, evaluation, inference, OCR
├── docs/                       Viva guide and saved detection review decisions
├── Dataset/
│   ├── Raw/                    Original Kaggle OCR images
│   └── processed/              Roboflow ZIP, imported and cleaned splits, subset, OCR review
├── input/                      Optional local demo images and clips
├── models/                     Pretrained YOLOv8n, trained detector, verified EasyOCR weights
├── notebooks/                  Dataset analysis and saved aggregate results
├── output/                     Audits, training runs, evaluation, predictions, OCR, caches
├── reference/                  Original reference project
├── .streamlit/                 Local server and theme settings
├── .venv/                      Local Python environment created during setup
└── requirements.txt            Pinned dependencies
```

`Dataset/`, `input/`, `reference/`, `.venv/`, and generated files in `output/` are local. Links to historical artifacts in these folders point to files created by the corresponding project steps.

## Open in VS Code

Open the cloned project folder. From the Command Palette, use **Python: Select Interpreter** and choose `.venv\Scripts\python.exe` inside that folder. Open `notebooks/dataset_analysis.ipynb` to inspect the saved aggregate results. To regenerate dataset image previews and reports locally, use the Jupyter extension, select the project interpreter as the kernel, and prepare both datasets, the cleaned detection data, and the OCR review CSV described below. The notebook writes reports to `output/phase2/` and `output/phase2b/`.

## YOLOv8 detection dataset

The detection dataset is **License Plate Recognition v1 (`raw-images`)** by **Roboflow Universe Projects**, licensed under **CC BY 4.0**. The publisher applied auto-orientation and reports no augmentation when generating v1. [Roboflow v1 dataset](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/1)

The export’s `README.dataset.txt` credits six upstream projects for the images and annotations. [LicensePlate_v2](https://universe.roboflow.com/carplates2/licenseplate_v2) · [LicensePlateImage ThresholdFiltered](https://universe.roboflow.com/a-stx8a/licenseplateimage_thresholdfiltered---roboflow/) · [Vehicle Registration Plates](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk) · [Placas](https://universe.roboflow.com/xavier-jimenez/placas-stcpz/) · [YOLO Training](https://universe.roboflow.com/yolo-training-jaqog/yolo-training-wis72/) · [Car License Plate](https://universe.roboflow.com/abdullahi-ayantayo/car-license-plate-eosye/)

| Split | Published images | Local images | Label files |
| --- | ---: | ---: | ---: |
| Train | 7,058 | 7,058 | 7,058 |
| Validation (`valid`) | 2,048 | 2,048 | 2,048 |
| Test | 1,020 | 1,020 | 1,020 |
| **Total** | **10,126** | **10,126** | **10,126** |

All images decoded and had matching label files. The audit counted **10,537 valid class-0 boxes** and found zero orphan labels, invalid class IDs, or malformed or out-of-bounds boxes. Nine labels were empty (five train, three validation, one test). The visual review found a plate crop and a street scene with partially obscured plates among these images. Review the empty labels before accepting them as background examples. The audit checked the label format and box geometry across the dataset and inspected placement on a sample of images. [Empty-label review sheet](output/phase2/detection_empty_label_review.jpg)

### Archive and layout

To prepare the original detection data, open the Roboflow v1 dataset page, click **Download**, select **YOLOv8**, and choose to download the ZIP. Sign in to Roboflow if prompted. Save the archive as `Dataset/processed/License Plate Recognition.v1-raw-images.yolov8.zip`. Extract it into `Dataset/processed/detection/` so that `train/`, `valid/`, `test/`, `README.dataset.txt`, and `README.roboflow.txt` are directly inside `detection/`. Keep each split’s `images/` and `labels/` folders and the exported filenames.

From the project folder, run this PowerShell command to check the local ZIP's fingerprint.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'Dataset\processed\License Plate Recognition.v1-raw-images.yolov8.zip'
```

Expected SHA-256 for the imported copy is `2b2724ebe682b2da7ec23f9ec0e82a4565ad19c685a10df08fe4218b4844a180`.

### How labels work

An image and its label file have the same filename stem. An image with two annotated plates has two rows in its label file. Each row has five values in this order.

```text
class_id x_center y_center width height
```

Class `0` means `license_plate`. Horizontal values are fractions of the image width and vertical values are fractions of the image height. An `x_center` of `0.5` puts the middle of the box halfway across the image. To draw the box, multiply the horizontal values by the image width and the vertical values by the image height. The notebook checks every row and overlays boxes on sample images from each split. [Ultralytics detection format](https://docs.ultralytics.com/datasets/detect/)

## Kaggle OCR evaluation

Download **Indian License Plate Images** from Kaggle and extract the `ALL` folder into `Dataset/Raw/` for optional OCR evaluation. Sign in to Kaggle if prompted. The original download contains **30,450 RGB PNGs** across four image sizes and occupies **727.6 MB** after extraction. These plate crops and rendered images are for checking EasyOCR, while the Roboflow full-scene images and boxes are the input to detector training. [Kaggle Indian License Plate Images](https://www.kaggle.com/datasets/umar1103/final-licence)

| Image size (pixels) | Total images | Review sample |
| --- | ---: | ---: |
| 175 × 40 | 10,000 | 66 |
| 200 × 100 | 4,000 | 26 |
| 512 × 128 | 6,050 | 40 |
| 512 × 256 | 10,400 | 68 |
| **Total** | **30,450** | **200** |

The review sample was selected without replacement from sorted paths in each size group, in the order shown above, with one random generator seeded at 42. The four groups were then shuffled together using that same generator. In the CSV, each candidate is the filename stem in uppercase with spaces removed. All 200 review crops opened successfully. All 200 rows are `unverified`, with blank `verified_text` fields, so OCR scoring awaits manual transcription.

### Verify the OCR sample by hand

To prepare a review on a fresh clone, create `Dataset/processed/ocr/ocr_evaluation.csv` with the header `image_path,candidate_text,verified_text,verification_status`. Add selected crop paths relative to the project, such as paths starting with `Dataset/Raw/ALL/`, and start each row with `verification_status` set to `unverified` and `verified_text` blank.

1. Open `Dataset/processed/ocr/ocr_evaluation.csv` in a spreadsheet editor and keep the text columns as text. Open each image using its project-relative `image_path`, or use the crop preview cell in the notebook's OCR section to see batches of 12 in CSV order.
2. Read the visible characters left to right and top to bottom for two-line plates. Write them in `verified_text` in uppercase without spaces and set `verification_status` to `verified`. If a readable image differs from the filename, enter what the image actually shows.
3. If you cannot read an image with confidence, leave `verified_text` empty and mark it `unreadable`. Keep the candidate text for comparison.

Later, exact-match OCR accuracy is the share of verified crops where the recognized text matches the human transcription after applying the same normalization to both. Exclude `unreadable` and `unverified` rows and report how many crops were scored. EasyOCR predictions are used only as the answers being scored.

## Phase 2 progress

The Roboflow import and dataset audit are complete. The saved notebook includes split counts, image dimensions, box distributions, sample overlays, overlap checks, and the Kaggle OCR review summary. Pillow reads and checks images, NumPy compares brightness values for the similarity check, pandas summarizes results, Matplotlib draws figures, and OpenCV draws box overlays.

The published splits contain **72 confirmed cross-split duplicate groups** covering 144 identical images. Of those groups, 47 span train and validation, 20 span train and test, and five span validation and test. The audit also found 67 repeated source-name groups and 94 apparent source-variant groups spanning splits, plus 809 visually similar cross-split pairs with different pixels. These checks overlap, and visual candidates require review. The sample comparisons confirm that some upstream images were already edited before the v1 export. [Overlap examples](output/phase2/detection_overlap_examples.png)

The publisher's splits are retained as the import record. Phase 2B uses a separate dataset for the cleaned splits.

### Phase 2 files

| File or folder | Purpose |
| --- | --- |
| `.venv/` | Isolated project Python and installed packages. |
| `requirements.txt` | Pinned project and notebook dependencies. |
| `Dataset/processed/detection/data.yaml` | The dataset export's split and class configuration. |
| `Dataset/processed/ocr/ocr_evaluation.csv` | Crop paths, candidate text, and fields for manual review. |
| `notebooks/dataset_analysis.ipynb` | Dataset counts, quality checks, plots, and image previews. |
| `output/phase2/` | Saved audit tables, overlap candidates, distribution plots, and sample previews. |

Original Kaggle files are stored locally in `Dataset/Raw/`. The local reference checkout in `reference/original_repo/` is Computer Vision Engineer’s AGPL-3.0 ANPR project. [Reference project](https://github.com/computervisioneng/automatic-number-plate-recognition-python-yolov8)

## Phase 2B cleaned detection dataset

`Dataset/processed/detection_clean/data.yaml` defines class `0: license_plate` and identifies the complete cleaned train, validation, and test folders. The Phase 3 subset comes from its train and validation splits.

| Split | Original images | Cleaned images | Cleaned share |
| --- | ---: | ---: | ---: |
| Train | 7,058 | 6,634 | 66.0% |
| Validation | 2,048 | 2,208 | 22.0% |
| Test | 1,020 | 1,203 | 12.0% |
| **Total** | **10,126** | **10,045** | **100%** |

Each of the 72 pixel-identical groups had different box coordinates or counts. The review compared overlays and kept the more complete annotation when needed. When both were usable, it preferred the test copy, then validation. The cleaned dataset excludes 71 redundant copies, both images with confirmed incorrect empty labels, the annotated twin of the plate-only crop, and seven other reviewed plate crops or collages whose box covered nearly the entire image. Seven reviewed empty-label images remain as negatives.

The visual audit reviewed all 94 cross-split source families and all 809 similar-image pairs. It also checked 33 same-split families and a numbered set of 999 rotation pairs. OpenCV aligned the rotation pairs by matching image details, and the few borderline cases were reviewed visually. Different vehicles sharing a camera view were treated as separate captures. Uncertain pairs remain in a separate review list. The split assignment follows all confirmed links, including chains of variants, and gives held-out splits priority. It uses targets of up to 12% test and 22% validation when assigning groups that could go into training.

The final revalidation found zero repeated pixel groups and zero confirmed related groups spanning splits. The 17 unresolved visual pairs are listed separately. Held-out scores remain provisional because scene and video IDs are incomplete, some views repeat within a split, and semantic box placement was checked on flagged and sampled images.

The [cleaning report](output/phase2b/cleaning_report.txt), [per-image manifest](output/phase2b/image_manifest.csv), [uncertain pairs](output/phase2b/uncertain_pairs.csv), and [full-image-box review](output/phase2b/full_image_box_review.jpg) are in `output/phase2b/`. Each confirmed relationship and exact-copy annotation decision has a CSV record there.

The [saved review decisions](docs/training_review/) provide the eight CSV inputs for the cleaning script. From the project folder, verify an existing cleaned dataset with the project interpreter.

```powershell
& '.\.venv\Scripts\python.exe' -B src\clean_detection_dataset.py --validate
```

The same command without `--validate` builds a cleaned copy from the downloaded Roboflow data and the saved review decisions when `Dataset/processed/detection_clean/` does not exist. The script uses Python's file and CSV tools to copy image-label pairs and record their provenance. Pillow decodes each image, SHA-256 checks decoded pixels for exact copies, and PyYAML reads the split configuration.

## Phase 3 lightweight YOLOv8n training

Transfer learning starts with the official YOLOv8n weights, which already learned visual features from COCO. Ultralytics adapts the detector to one class, `license_plate`, and fine-tunes it on plate boxes. The model learns from the training split, and validation selects the best checkpoint. The 1,203-image test split stays held out. [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8) · [Official pretrained checkpoint](https://huggingface.co/Ultralytics/YOLOv8/blob/main/yolov8n.pt)

To reproduce the training, use a fresh clone with the CUDA Python environment from the Windows instructions and the [Roboflow v1 export](#archive-and-layout) extracted into `Dataset/processed/detection/`. Existing runs stay in their own workspace. Confirm the CUDA check prints `True` before running training. From the project folder, run the following commands in order.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -c "import torch; print(torch.cuda.is_available())"
& $python setup_models.py --training
& $python -B src\clean_detection_dataset.py
& $python -B src\train_detector.py subset
& $python -B src\train_detector.py baseline --batch 4 --keep-installed-model
```

To continue an interrupted run from its last completed epoch, run `& $python -B src\train_detector.py resume --keep-installed-model`. To score the reproduced best checkpoint on the held-out split, run the command below.

```powershell
& $python -B src\evaluate_detector.py --weights 'output\runs\yolov8n_small\weights\best.pt'
```

The lightweight dataset has 1,000 training and 200 validation pairs in `Dataset/processed/detection_small/`. Seed 42 selects a proportional sample from filename families, which roughly represent different scenes, and from groups based on plate-box area. The largest plate in a sampled image covers less than 1%, 1% to under 5%, or at least 5% of the image. Both splits include all three size ranges and dark, midrange, and bright images. `selection.csv` records each source image path.

Training starts from `models/yolov8n.pt` and uses `Dataset/processed/detection_small/data.yaml`. The run goes to `output/runs/yolov8n_small/`. The script estimates runtime after each completed epoch and can stop at a saved checkpoint near the 20-minute budget. Resume uses the lightweight run's `weights/last.pt` after an interruption. Ultralytics saves the optimizer and epoch state with each completed epoch and strips that state when the run finishes normally. Hardware and runtime can affect the final weights and scores. [Ultralytics resume documentation](https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings)

| Parameter | Baseline value | What it controls |
| --- | --- | --- |
| `epochs` | 5 | Maximum passes through the training subset. |
| `imgsz` | 416 | Model input size used for resizing and padding. |
| `batch` | 4 | Images processed per training step. Batch 2 uses less GPU memory. |
| `device`, `workers` | 0, 2 | The first NVIDIA GPU and two data-loading workers. |
| `seed`, `optimizer` | 42, `auto` | Repeatable sampling and Ultralytics' choice of weight-update algorithm. |
| `amp`, `cache` | `True`, `False` | Mixed-precision training and image loading from disk. Ultralytics may still save a small label index. |

Ultralytics saves `best.pt`, `last.pt`, `args.yaml`, `results.csv`, the training and validation graphs, and the precision and recall curves with the run. After baseline training finishes, the script records the epoch count, duration, and best-checkpoint validation metrics in `training_summary.json`. The original best checkpoint was copied to `models/license_plate_detector.pt` for inference. With `--keep-installed-model`, the reproduced checkpoint stays in the run directory. Precision measures how many predicted plates are correct. Recall measures how many annotated plates the detector finds. mAP50 measures average precision at 50% box overlap, and mAP50–95 averages it over a range of overlap thresholds.

The earlier GPU smoke test verified batch 4 and AMP. Its checkpoints and scores are stored separately. [Smoke-test summary](output/runs/yolov8n_smoke_b4/training_summary.json)

### Lightweight baseline results

The RTX 3050 completed **5 of 5 epochs** in **329.59 seconds** (about 5 minutes 30 seconds), including setup and final validation. The first epoch took 93 seconds, including validation and checkpoint saving, and projected an 8.3-minute run. Later epochs took about 48 seconds each. AMP stayed active and `optimizer=auto` selected AdamW. [Epoch timings](output/runs/yolov8n_small/epoch_times.csv) · [Training configuration](output/runs/yolov8n_small/args.yaml)

| Best checkpoint on the 200-image validation subset | Score |
| --- | ---: |
| Precision | 96.84% |
| Recall | 93.03% |
| mAP50 | 96.36% |
| mAP50–95 | 60.50% |

This lightweight baseline may be less accurate on unfamiliar scenes than a model trained on the complete dataset. The scores describe the 200-image validation subset. The selection contains no background-only images. Each of the 17 documented uncertain pairs had at least one image outside the subset. Unknown scene and video relationships remain possible. [Validation summary](output/runs/yolov8n_small/training_summary.json)

The run preserves [best.pt](output/runs/yolov8n_small/weights/best.pt), [last.pt](output/runs/yolov8n_small/weights/last.pt), [results.csv](output/runs/yolov8n_small/results.csv), and the [loss and metric graphs](output/runs/yolov8n_small/results.png). The model for later inference is the copy at [models/license_plate_detector.pt](models/license_plate_detector.pt).

## Phase 4 model evaluation and plate detection

The goal is to measure the fixed Phase 3 checkpoint on the complete held-out test split and use it to locate and crop plates in individual images. Both scripts load `models/license_plate_detector.pt` by default. Run the commands from the project folder.

```powershell
& '.\.venv\Scripts\python.exe' -B src\evaluate_detector.py
& '.\.venv\Scripts\python.exe' -B src\detect_plate.py 'input\images\your_image.jpg' --conf 0.25
& '.\.venv\Scripts\python.exe' -B src\detect_plate.py --samples
```

### Held-out test results

Ultralytics evaluated all 1,203 images and 1,227 annotated plates from the cleaned test split at image size 416, batch 4, CUDA GPU 0, and two workers. The evaluation took **59.78 seconds** from the start of the Ultralytics call through plot saving. It used a temporary copy inside `output/` for the test label cache. [Test metrics](output/evaluation/test/metrics.json)

| Metric | Phase 3 validation (200 images) | Phase 4 test (1,203 images) | Change (percentage points) |
| --- | ---: | ---: | ---: |
| Precision | 96.84% | 95.54% | −1.30 |
| Recall | 93.03% | 94.18% | +1.14 |
| mAP50 | 96.36% | 96.65% | +0.29 |
| mAP50–95 | 60.50% | 59.95% | −0.56 |

The evaluation uses a 0.001 confidence floor so the precision–recall curve can include low-scoring predictions. The confusion matrix uses that floor at 0.50 IoU. Summary precision and recall are taken at the best F1 point on the curve. The image detector uses a default confidence cutoff of 0.25. [Confusion matrix](output/evaluation/test/confusion_matrix.png) · [Precision–recall curve](output/evaluation/test/BoxPR_curve.png) · [F1 versus confidence](output/evaluation/test/BoxF1_curve.png) · [Ultralytics metric definitions](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

### Image detection and examples

A **bounding box** is the rectangle around a predicted plate. The script returns its left, top, right, and bottom pixel coordinates plus a **confidence score**, which measures how strongly the model favors that prediction. OpenCV draws boxes on a copy and crops each plate from the original pixels. If no plate reaches the threshold, the script saves an annotated image with a message. **IoU** divides the area shared by a predicted and labeled box by the area covered by either box. An IoU of 1 means the boxes line up exactly.

Seed 42 produced ten representative samples. One extra example from a separate seeded pool illustrates a second failure. At confidence 0.25, the sample run took **15.92 seconds** and saved **11 annotated images and 11 crops**. Ten predictions matched an annotated plate at IoU 0.50 or higher. Two labels were missed, and one prediction matched a watermark. Green boxes show predictions. Orange boxes mark labels that had no matching prediction. The sample counts describe the selected examples. [Sample report](output/predictions/test_samples_conf_0.25/sample_results.csv) · [Crops](output/crops/test_samples_conf_0.25/) · [Night-time false positive](output/predictions/test_samples_conf_0.25/sample_07_annotated.jpg) · [Missed distant plate](output/predictions/test_samples_conf_0.25/sample_11_annotated.jpg)

The single-image command was also checked on one image with a plate and one background-only image. The first printed its coordinates and confidence and saved a crop. The second saved the no-detection message and produced zero crops.

The test metrics remain provisional. Phase 2B documented 17 uncertain cross-split pairs in the cleaned dataset and incomplete scene and video identifiers. The test set also contains only two background-only images. Small or distant plates, glare or poor lighting, and text resembling a plate can cause missed or incorrect detections.

## Phase 5 plate preprocessing and OCR

EasyOCR 1.7.2 loads both weights from `models/easyocr/model/`. The weights matched JaidedAI’s published MD5 checksums. The inference script uses local files with automatic downloads disabled and keeps its cache under `output/cache/`. [Official EasyOCR Model Hub](https://www.jaided.ai/easyocr/modelhub/) · [EasyOCR 1.7.2 checksums](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/easyocr/config.py)

| Weight file | Official MD5 |
| --- | --- |
| `english_g2.pth` | `5864788e1821be9e454ec108d61b887d` |
| `craft_mlt_25k.pth` | `2f8227d2def4037cdb3b34389dcf9ec1` |

`src/ocr_plate.py` reuses the Phase 4 YOLOv8n detector to locate each plate. OpenCV converts the crop to grayscale, enlarges it to a height of at least 96 pixels, improves local contrast with CLAHE, and adds a six-pixel border. CRAFT identifies text regions inside each crop, and English Gen2 reads them. The script combines fragments from top to bottom and left to right, uppercases the text, and removes spaces and separators. It saves the original and processed crops and a CSV with plate detection confidence and OCR confidence as separate fields. Full images also get an annotated copy under `output/ocr/`.

**Detection metrics** measure plate localization across a labeled split. **Detection confidence** scores an individual predicted box. **OCR confidence** averages EasyOCR's scores for the reported text fragments from one plate. **OCR accuracy** measures how often the complete prediction matches a verified human transcription.

Run these commands from the project folder.

```powershell
& '.\.venv\Scripts\python.exe' -B src\ocr_plate.py 'input\images\your_image.jpg'
& '.\.venv\Scripts\python.exe' -B src\ocr_plate.py 'output\crops\test_samples_conf_0.25\sample_08_plate_01.jpg' --crop
& '.\.venv\Scripts\python.exe' -B src\ocr_plate.py --evaluate
```

The evaluation scores only review rows with a verified transcription. It compares the normalized prediction with the normalized transcription character for character. The current review has 200 records and zero verified transcriptions, so exact-match accuracy is unavailable. [OCR evaluation summary](output/ocr/evaluation/summary.json)

The GPU check covered a two-line crop, full images, and an image with no plate. The two-line crop produced `54S50882`. The mixed-script example produced extra characters, and the angled Latin plate showed character substitutions. Clipped, blurred, or low-contrast crops can also cause errors. [Two-line crop](output/ocr/demo_two_line_crop/plates.csv) · [Mixed-script example](output/ocr/demo_full_image/annotated.jpg) · [Angled plate](output/ocr/CarLongPlate275_jpg.rf.b31526d21f48154e43d48ef037a29755/annotated.jpg) · [No-plate example](output/ocr/demo_no_plate/annotated.jpg)

## Phase 6 local Streamlit website

Streamlit turns a Python script into a browser interface. Run `.\run_app.bat` or use this command from the project folder. Open the local URL printed in the terminal. The default is `http://127.0.0.1:8501`. If that port is occupied, Streamlit prints the next available one. Press Ctrl+C in the terminal to stop the server.

```powershell
& '.\.venv\Scripts\python.exe' -m streamlit run app.py
```

- **Image mode** accepts JPG, JPEG, and PNG files up to 10 MB. Choose **Detect Number Plate** to see the original image, annotated boxes, and one crop per detected plate.
- **Video mode** accepts MP4 files up to 50 MB. Choose **Analyze Video** to sample a frame roughly every two seconds from the first 24 seconds, up to 12 frames. The app shows processing progress, up to six annotated previews, and frame numbers starting at 1.
- **Results** include recognized text, detection confidence, OCR confidence, and status. Use **Download CSV** to save the table. The sidebar detection threshold starts at 0.25. Raising it filters out more predicted boxes. An empty text field means the app did not obtain a reading.

| File | Role |
| --- | --- |
| `app.py` | Builds the Streamlit controls and results view. It caches the loaded models, samples videos, and prepares the CSV. |
| `src/detect_plate.py` | Decodes images and runs the trained YOLOv8n model to find each plate's bounding box. |
| `src/ocr_plate.py` | Crops and improves plate images with OpenCV, reads their characters with EasyOCR, and prepares the annotated image. |

The app loads `models/license_plate_detector.pt` and the verified English Gen2 and CRAFT weights in `models/easyocr/model/`. EasyOCR uses local weights with downloads disabled. The models are reused across uploads and use CUDA when available. The server binds to localhost, keeps its caches in `output/`, and removes each temporary MP4 after processing.

## Phase 7 final verification

The local server and its health endpoint returned HTTP 200. Streamlit's test runner exercised the upload controls, actual model inference, image previews, results table, and CSV data in **35.58 seconds**. The manual browser session was unavailable. [Streamlit test runner](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

| Check | Observed result |
| --- | --- |
| Single-plate JPG | One crop and recognized text in 27.83 seconds, including first model load. The crop matched the predicted box, preprocessing produced a grayscale image, and both displayed confidence values matched the CSV. |
| Multi-plate JPG | Four crops and four result rows in 0.50 seconds after model loading. |
| Background PNG | No-plate message and status in 0.06 seconds. |
| 26-second MP4 assembled from sample images | 12 samples, six previews, and frame numbers 1, 11, through 111 in the CSV in 0.94 seconds. The temporary upload was removed. |
| Invalid JPG and MP4 | Readable error messages and no stale results. |

### Windows portability verification

A disposable Windows project in a folder with spaces ran the official CPU-only wheels `torch 2.14.1+cpu` and `torchvision 0.29.1+cpu`. The test imported installed dependencies, including OpenCV, EasyOCR, Streamlit, and Ultralytics, from the original project's `.venv`. YOLOv8n detected one plate on the generated test image, and EasyOCR read `ANPR123` from the test crop. A completely fresh installation of all dependencies has not been fully verified.

The batch launcher returned HTTP 200 when started from outside a project folder with spaces. CUDA inference also passed on a sample image and a short MP4 in the original environment.

### Manual demo for the viva

1. Run the launch command above and open the printed local URL. Keep the confidence slider at **0.25**.
2. In **Image** mode, upload the single-plate JPG, click **Detect Number Plate**, and point out the original, rectangle, crop, recognized text, and two confidence values. Compare the text with the visible crop. [Single-plate JPG](Dataset/processed/detection_clean/test/images/CarLongPlate275_jpg.rf.b31526d21f48154e43d48ef037a29755.jpg)
3. Upload the multi-plate JPG and show that each crop has a row. Click **Download CSV** and open it in a text editor. To retain leading zeros in a spreadsheet, import the recognized-plate column as text. [Multi-plate JPG](Dataset/processed/detection_clean/test/images/1649292507305_jpeg_jpg.rf.52b046b1f1e5be04a23c7296ddd0cbe6.jpg)
4. Upload the background image and check the no-plate message. To try the invalid-file case, upload a small text file saved with a `.jpg` extension and check the error message. [Background JPG](Dataset/processed/detection_clean/test/images/image28_jpeg_jpg.rf.8d2d3b10a137dbfeaa66e07b463f9d48.jpg)
5. If you have a short, playable MP4, switch to **Video** and click **Analyze Video**. Show the sampled frames and frame numbers in the CSV. Explain the difference between a sampled frame and a tracked vehicle.

### Limitations and future improvements

- Short appearances can fall between sampled frames, and the same plate can appear in multiple rows. MP4 decoding depends on the available OpenCV codec. Real driving footage remains untested.
- Small, blurred, dark, angled, or mixed-script plates can cause missed detections or character errors. The OCR review has zero verified transcriptions, so exact-match OCR accuracy remains unavailable.
- Detection scores remain provisional due to the 17 unresolved cross-split pairs in the cleaned dataset, incomplete scene identifiers, and few background-only test images. The detector was trained on a small subset.
- Future work can verify the OCR review crops by hand, score exact-match accuracy, and collect short clips and more background examples with known scene IDs. Those examples would help test motion blur, lighting changes, and false detections.

The website resolves paths from the project folder and uses local weights. Dataset scripts resolve split folders relative to each YAML file, including for older local exports.
