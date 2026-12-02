# Automatic Number Plate Recognition

B.Tech Computer Vision project using YOLOv8n to locate license plates, OpenCV to crop and process them, and EasyOCR to read their characters. A local Streamlit app lets you upload images and videos, review predictions, and export a CSV.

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
D:\ANPR
├── app.py                      Streamlit entry point
├── src/                        Dataset cleaning, training, evaluation, inference, OCR
├── docs/                       Viva guide
├── Dataset/
│   ├── Raw/                    Original Kaggle OCR images
│   └── processed/              Roboflow ZIP, imported and cleaned splits, subset, OCR review
├── input/                      Optional local demo images and clips
├── models/                     Pretrained YOLOv8n, trained detector, verified EasyOCR weights
├── notebooks/                  Dataset analysis and saved cell outputs
├── output/                     Audits, training runs, evaluation, predictions, OCR, caches
├── reference/                  Original reference project
├── .streamlit/                 Local server and theme settings
├── .venv/                      Existing Python environment
└── requirements.txt            Pinned dependencies
```

## Continue in VS Code

1. In VS Code, choose **File > Open Folder** and open `D:\ANPR`.
2. Run **Python: Select Interpreter** from the Command Palette and choose `D:\ANPR\.venv\Scripts\python.exe`.
3. Open a new integrated PowerShell terminal. The workspace settings give it the D: paths for temporary files and caches. Run `& ".\.venv\Scripts\python.exe" -m pip check` for a quick dependency check. For the notebook, also select the D: interpreter as its kernel.

Save browser-downloaded datasets to `Dataset/processed/` under D:. Keep model weights in `models/`, training runs in `output/runs/`, and generated videos in `output/`. The project Ultralytics settings point to these dataset, weight, and run directories. New VS Code terminals use `output/install-temp/` for temporary work and `output/cache/` for package and library caches.

## Set up the Python environment

For the completed D: project, use the existing environment and [website launch command](#phase-6-local-streamlit-website). Run the installation block below only if you need to rebuild a missing environment. It creates `.venv` with Anaconda Python 3.13 and puts temporary package files on D:. If your Python 3.13 is installed elsewhere, replace the executable path. The app requires the local detector and EasyOCR weights listed in the website section.

```powershell
Set-Location -LiteralPath 'D:\ANPR'
$anprInstallTemp = 'D:\ANPR\output\install-temp'
New-Item -ItemType Directory -Path $anprInstallTemp -Force | Out-Null
$env:TEMP = $anprInstallTemp
$env:TMP = $anprInstallTemp
$env:PIP_CACHE_DIR = Join-Path (Get-Location) 'output/cache/pip'
& "C:\Users\HP\anaconda3\python.exe" -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
& ".\.venv\Scripts\python.exe" -m pip check
& ".\.venv\Scripts\python.exe" -c "import cv2, easyocr, matplotlib, pandas, streamlit, torch, ultralytics; print('Imports OK'); print('PyTorch CUDA build', torch.version.cuda); print('CUDA available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA device available')"
```

The PyTorch wheel includes the CUDA runtime used to talk to the NVIDIA driver. `nvidia-smi` reports the hardware and driver. `torch.cuda.is_available()` tests whether the Python environment can use the GPU. Pandas reads tables, Matplotlib draws plots, and `ipykernel` runs the notebook in the project's Python environment. This setup uses the [CUDA 12.6 PyTorch wheels](https://pytorch.org/get-started/previous-versions/) and the [headless Ultralytics distribution](https://docs.ultralytics.com/quickstart).

The D: virtual environment passed the import checks and `pip check` with Python 3.13.9. PyTorch 2.14.1 with CUDA 12.6 detected the RTX 3050 Laptop GPU with 4 GiB of VRAM and ran a tensor calculation on it.

In VS Code, open `notebooks/dataset_analysis.ipynb` with the Jupyter extension, select `D:\ANPR\.venv\Scripts\python.exe` as the kernel, and choose **Run All**. Save the notebook to keep the cell outputs. The first code cell prints the interpreter path. The original audit writes to `output/phase2/`, and the cleaning section writes its summary and comparison chart to `output/phase2b/`.

## YOLOv8 detection dataset

The detection dataset is **License Plate Recognition v1 (`raw-images`)** by **Roboflow Universe Projects**, licensed under **CC BY 4.0**. The publisher applied auto-orientation and reports no augmentation when generating v1. The bundled attribution lists six upstream projects whose images and annotations were used. [Roboflow v1 dataset](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/1) · [Upstream dataset credits](Dataset/processed/detection/README.dataset.txt)

| Split | Published images | Local images | Label files |
| --- | ---: | ---: | ---: |
| Train | 7,058 | 7,058 | 7,058 |
| Validation (`valid`) | 2,048 | 2,048 | 2,048 |
| Test | 1,020 | 1,020 | 1,020 |
| **Total** | **10,126** | **10,126** | **10,126** |

All images decoded and had matching label files. The audit counted **10,537 valid class-0 boxes** and found zero orphan labels, invalid class IDs, or malformed or out-of-bounds boxes. Nine labels were empty (five train, three validation, one test). The visual review found a plate crop and a street scene with partially obscured plates among these images. Review the empty labels before accepting them as background examples. The audit checked the label format and box geometry across the dataset and inspected placement on a sample of images. [Empty-label review sheet](output/phase2/detection_empty_label_review.jpg)

### Archive and layout

The downloaded `License Plate Recognition.v1-raw-images.yolov8.zip` is in `Dataset/processed/`. Every ZIP entry passed its CRC check before extraction. The import preserved the published `train/`, `valid/`, and `test/` folders, each with `images/` and `labels/` subfolders. The destination is `Dataset/processed/detection/`. It includes both original attribution files and the local `data.yaml` for the D: workspace.

From `D:\ANPR`, run this PowerShell command to check the local ZIP's fingerprint.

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

The existing download in `Dataset/Raw/ALL/` contains **30,450 RGB PNGs** and occupies **727.6 MB**. It has four image sizes and no bounding-box annotations or preset splits. Use it to check how well EasyOCR reads a plate crop. [Kaggle Indian License Plate Images](https://www.kaggle.com/datasets/umar1103/final-licence)

| Image size (pixels) | Total images | Review sample |
| --- | ---: | ---: |
| 175 × 40 | 10,000 | 66 |
| 200 × 100 | 4,000 | 26 |
| 512 × 128 | 6,050 | 40 |
| 512 × 256 | 10,400 | 68 |
| **Total** | **30,450** | **200** |

The review sample was selected without replacement from sorted paths in each size group, in the order shown above, with one random generator seeded at 42. The four groups were then shuffled together using that same generator. In the CSV, each candidate is the filename stem in uppercase with spaces removed. All 200 review crops opened successfully. All 200 rows are `unverified`, with blank `verified_text` fields, so OCR scoring awaits manual transcription.

### Verify the OCR sample by hand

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
| `.vscode/settings.json` | D: interpreter and terminal storage settings. |
| `Dataset/processed/detection/data.yaml` | D: paths for the imported Roboflow splits and class `0: license_plate`. |
| `Dataset/processed/ocr/ocr_evaluation.csv` | Crop paths, candidate text, and fields for manual review. |
| `notebooks/dataset_analysis.ipynb` | Dataset counts, quality checks, plots, and image previews. |
| `output/phase2/` | Saved audit tables, overlap candidates, distribution plots, and sample previews. |

Original Kaggle files and the reference clone remain in `Dataset/Raw/` and `reference/original_repo/`.

## Phase 2B cleaned detection dataset

`Dataset/processed/detection_clean/data.yaml` defines class `0: license_plate` and points to the complete cleaned train, validation, and test folders on D:. The Phase 3 subset comes from its train and validation splits.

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

From `D:\ANPR`, verify the existing cleaned dataset with the project interpreter.

```powershell
& '.\.venv\Scripts\python.exe' -B src\clean_detection_dataset.py --validate
```

The same command without `--validate` builds a new cleaned dataset from the saved review decisions when the destination is empty. The script uses Python's file and CSV tools to copy image-label pairs and record their provenance. Pillow decodes each image and SHA-256 checks decoded pixels for exact copies.

## Phase 3 lightweight YOLOv8n training

Transfer learning starts with the official YOLOv8n weights, which already learned visual features from COCO. Ultralytics adapts the detector to one class, `license_plate`, and fine-tunes it on plate boxes. The model learns from the training split, and validation selects the best checkpoint. The 1,203-image test split stays held out. [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8) · [Official pretrained checkpoint](https://huggingface.co/Ultralytics/YOLOv8/blob/main/yolov8n.pt)

The lightweight dataset has 1,000 training and 200 validation pairs in `Dataset/processed/detection_small/`. Seed 42 selects a proportional sample from filename families, which roughly represent different scenes, and from groups based on plate-box area. The largest plate in a sampled image covers less than 1%, 1% to under 5%, or at least 5% of the image. Both splits include all three size ranges and dark, midrange, and bright images. `selection.csv` records each source image path. Run these PowerShell commands from `D:\ANPR`.

```powershell
# Create the subset on a fresh workspace.
& '.\.venv\Scripts\python.exe' -B src\train_detector.py subset
# Train the lightweight baseline on a fresh run directory.
& '.\.venv\Scripts\python.exe' -B src\train_detector.py baseline --batch 4
# Continue an interrupted baseline from its last completed epoch.
& '.\.venv\Scripts\python.exe' -B src\train_detector.py resume
```

Training starts from `models/yolov8n.pt` and uses `Dataset/processed/detection_small/data.yaml`. The run goes to `output/runs/yolov8n_small/`. The script estimates runtime after each completed epoch and can stop at a saved checkpoint near the 20-minute budget. Resume uses the lightweight run's `weights/last.pt` after an interruption. Ultralytics saves the optimizer and epoch state with each completed epoch and strips that state when the run finishes normally. [Ultralytics resume documentation](https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings)

| Parameter | Baseline value | What it controls |
| --- | --- | --- |
| `epochs` | 5 | Maximum passes through the training subset. |
| `imgsz` | 416 | Model input size used for resizing and padding. |
| `batch` | 4 | Images processed per training step. Batch 2 uses less GPU memory. |
| `device`, `workers` | 0, 2 | The first NVIDIA GPU and two data-loading workers. |
| `seed`, `optimizer` | 42, `auto` | Repeatable sampling and Ultralytics' choice of weight-update algorithm. |
| `amp`, `cache` | `True`, `False` | Mixed-precision training and image loading from disk. Ultralytics may still save a small label index. |

Ultralytics saves `best.pt`, `last.pt`, `args.yaml`, `results.csv`, the training and validation graphs, and the precision and recall curves with the run. After baseline training finishes, the script records the epoch count, duration, and best-checkpoint validation metrics in `training_summary.json` and copies `best.pt` to `models/license_plate_detector.pt`. Precision measures how many predicted plates are correct. Recall measures how many annotated plates the detector finds. mAP50 measures average precision at 50% box overlap, and mAP50–95 averages it over a range of overlap thresholds.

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

The goal is to measure the fixed Phase 3 checkpoint on the complete held-out test split and use it to locate and crop plates in individual images. Both scripts load `models/license_plate_detector.pt`. Run the commands from `D:\ANPR`.

```powershell
& '.\.venv\Scripts\python.exe' -B src\evaluate_detector.py
& '.\.venv\Scripts\python.exe' -B src\detect_plate.py 'D:\ANPR\input\images\your_image.jpg' --conf 0.25
& '.\.venv\Scripts\python.exe' -B src\detect_plate.py --samples
```

### Held-out test results

Ultralytics evaluated all 1,203 images and 1,227 annotated plates from the cleaned test split at image size 416, batch 4, CUDA GPU 0, and two workers. The evaluation took **59.78 seconds** from the start of the Ultralytics call through plot saving. It used a temporary copy on D: for the test label cache. [Test metrics](output/evaluation/test/metrics.json)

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

EasyOCR 1.7.2 is installed in the D: virtual environment. Both pretrained weights matched JaidedAI's published MD5 checksums and loaded on CUDA from `D:\ANPR\models\easyocr\model`. The direct release links timed out, so the verified weights were copied from an existing local EasyOCR cache. The script uses local weights with automatic downloads disabled and keeps its cache under `output/cache/` on D:. [Model verification](output/ocr/model_verification.json) · [Official EasyOCR Model Hub](https://www.jaided.ai/easyocr/modelhub/) · [EasyOCR 1.7.2 checksums](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/easyocr/config.py)

| Weight file | Official MD5 |
| --- | --- |
| `english_g2.pth` | `5864788e1821be9e454ec108d61b887d` |
| `craft_mlt_25k.pth` | `2f8227d2def4037cdb3b34389dcf9ec1` |

`src/ocr_plate.py` reuses the Phase 4 YOLOv8n detector to locate each plate. OpenCV converts the crop to grayscale, enlarges it to a height of at least 96 pixels, improves local contrast with CLAHE, and adds a six-pixel border. CRAFT identifies text regions inside each crop, and English Gen2 reads them. The script combines fragments from top to bottom and left to right, uppercases the text, and removes spaces and separators. It saves the original and processed crops and a CSV with plate detection confidence and OCR confidence as separate fields. Full images also get an annotated copy under `output/ocr/`.

**Detection metrics** measure plate localization across a labeled split. **Detection confidence** scores an individual predicted box. **OCR confidence** averages EasyOCR's scores for the reported text fragments from one plate. **OCR accuracy** measures how often the complete prediction matches a verified human transcription.

Run these commands from `D:\ANPR`.

```powershell
& '.\.venv\Scripts\python.exe' -B src\ocr_plate.py 'D:\ANPR\input\images\your_image.jpg'
& '.\.venv\Scripts\python.exe' -B src\ocr_plate.py 'D:\ANPR\output\crops\test_samples_conf_0.25\sample_08_plate_01.jpg' --crop
& '.\.venv\Scripts\python.exe' -B src\ocr_plate.py --evaluate
```

The evaluation scores only review rows with a verified transcription. It compares the normalized prediction with the normalized transcription character for character. The current review has 200 records and zero verified transcriptions, so exact-match accuracy is unavailable. [OCR evaluation summary](output/ocr/evaluation/summary.json)

The GPU check covered a two-line crop, full images, and an image with no plate. The two-line crop produced `54S50882`. The mixed-script example produced extra characters, and the angled Latin plate showed character substitutions. Clipped, blurred, or low-contrast crops can also cause errors. [Two-line crop](output/ocr/demo_two_line_crop/plates.csv) · [Mixed-script example](output/ocr/demo_full_image/annotated.jpg) · [Angled plate](output/ocr/CarLongPlate275_jpg.rf.b31526d21f48154e43d48ef037a29755/annotated.jpg) · [No-plate example](output/ocr/demo_no_plate/annotated.jpg)

## Phase 6 local Streamlit website

Streamlit turns a Python script into a browser interface. Run the app from the project directory using the existing D: virtual environment. Open the local URL printed in the terminal. The default is `http://127.0.0.1:8501`. If that port is occupied, Streamlit prints the next available one. Press Ctrl+C in the terminal to stop the server.

```powershell
Set-Location -LiteralPath 'D:\ANPR'
& 'D:\ANPR\.venv\Scripts\python.exe' -m streamlit run app.py
```

- **Image mode** accepts JPG, JPEG, and PNG files up to 10 MB. Choose **Detect Number Plate** to see the original image, annotated boxes, and one crop per detected plate.
- **Video mode** accepts MP4 files up to 50 MB. Choose **Analyze Video** to sample a frame roughly every two seconds from the first 24 seconds, up to 12 frames. The app shows processing progress, up to six annotated previews, and frame numbers starting at 1.
- **Results** include recognized text, detection confidence, OCR confidence, and status. Use **Download CSV** to save the table. The sidebar detection threshold starts at 0.25. Raising it filters out more predicted boxes. An empty text field means the app did not obtain a reading.

| File | Role |
| --- | --- |
| `app.py` | Builds the Streamlit controls and results view. It caches the loaded models, samples videos, and prepares the CSV. |
| `src/detect_plate.py` | Decodes images and runs the trained YOLOv8n model to find each plate's bounding box. |
| `src/ocr_plate.py` | Crops and improves plate images with OpenCV, reads their characters with EasyOCR, and prepares the annotated image. |

The app loads `models/license_plate_detector.pt` and the verified English Gen2 and CRAFT weights in `models/easyocr/model/`. EasyOCR uses local weights with downloads disabled. The models are reused across uploads and use CUDA when available. The server binds to localhost, keeps its caches on D:, and removes each temporary MP4 after processing.

## Phase 7 final verification

The local server and its health endpoint returned HTTP 200. Streamlit's test runner exercised the upload controls, actual model inference, image previews, results table, and CSV data in **35.58 seconds**. The manual browser session was unavailable. [Streamlit test runner](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest)

| Check | Observed result |
| --- | --- |
| Single-plate JPG | One crop and recognized text in 27.83 seconds, including first model load. The crop matched the predicted box, preprocessing produced a grayscale image, and both displayed confidence values matched the CSV. |
| Multi-plate JPG | Four crops and four result rows in 0.50 seconds after model loading. |
| Background PNG | No-plate message and status in 0.06 seconds. |
| 26-second MP4 assembled from sample images | 12 samples, six previews, and frame numbers 1, 11, through 111 in the CSV in 0.94 seconds. The temporary upload was removed. |
| Invalid JPG and MP4 | Readable error messages and no stale results. |

### Manual demo for the viva

1. Run the launch command above and open the printed local URL. Keep the confidence slider at **0.25**.
2. In **Image** mode, upload the single-plate JPG, click **Detect Number Plate**, and point out the original, rectangle, crop, recognized text, and two confidence values. Compare the text with the visible crop. [Single-plate JPG](Dataset/processed/detection_clean/test/images/CarLongPlate275_jpg.rf.b31526d21f48154e43d48ef037a29755.jpg)
3. Upload the multi-plate JPG and show that each crop has a row. Click **Download CSV**, save it on D:, and open it in a text editor. To retain leading zeros in a spreadsheet, import the recognized-plate column as text. [Multi-plate JPG](Dataset/processed/detection_clean/test/images/1649292507305_jpeg_jpg.rf.52b046b1f1e5be04a23c7296ddd0cbe6.jpg)
4. Upload the background image and check the no-plate message. To try the invalid-file case, upload a small text file saved on D: with a `.jpg` extension and check the error message. [Background JPG](Dataset/processed/detection_clean/test/images/image28_jpeg_jpg.rf.8d2d3b10a137dbfeaa66e07b463f9d48.jpg)
5. If you have a short, playable MP4 on D:, switch to **Video** and click **Analyze Video**. Show the sampled frames and frame numbers in the CSV. Explain the difference between a sampled frame and a tracked vehicle.

### Limitations and future improvements

- Short appearances can fall between sampled frames, and the same plate can appear in multiple rows. MP4 decoding depends on the available OpenCV codec. Real driving footage remains untested.
- Small, blurred, dark, angled, or mixed-script plates can cause missed detections or character errors. The OCR review has zero verified transcriptions, so exact-match OCR accuracy remains unavailable.
- Detection scores remain provisional due to the 17 unresolved cross-split pairs in the cleaned dataset, incomplete scene identifiers, and few background-only test images. The detector was trained on a small subset.
- Future work can verify the OCR review crops by hand, score exact-match accuracy, and collect short clips and more background examples with known scene IDs. Those examples would help test motion blur, lighting changes, and false detections.

The website resolves paths from the project folder and uses local weights. If you move the workspace, update the absolute `path` entries in the dataset YAML files before running a dataset or evaluation command.
