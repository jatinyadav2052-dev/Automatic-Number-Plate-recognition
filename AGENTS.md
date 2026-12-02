# Automatic Number Plate Recognition

## Work in phases

- Work only on the phase the student has approved. At the end, explain what changed, how the code and algorithms work, what each library does, and the commands to run. Wait for approval before the next phase.
- Phase 1 covers the workspace, dataset, reference, environment, and setup files. Training and Streamlit development are later phases.

## Data and reference

- Treat `Dataset/Raw/` and `reference/original_repo/` as read-only. Write derived datasets under `Dataset/processed/` and generated results under `output/`.
- The Kaggle download contains plate crops and rendered text images. Filename text is a candidate OCR label to verify against the image. Keep any OCR evaluation list outside the raw dataset.
- Train the detector only when full images with verified bounding-box labels are available. Use one class, `license_plate`. Preserve valid provided splits, or document a reproducible split and keep related images together. Never fabricate labels or use crop edges as ground-truth boxes for full-scene detection.

## Implementation

- Use simple Python functions and keep the number of modules small. Add short comments that explain why important steps are needed. Reuse the same inference functions for image and video inputs and for the Streamlit app.
- Use Ultralytics YOLOv8n for plate detection, OpenCV for cropping and image enhancement, EasyOCR for plate text, and Streamlit for uploads, results, CSV downloads, and evaluation displays.
- Support image and video uploads and show bounding boxes, crops, recognized text, and confidence scores. Process videos frame by frame and include frame numbers or timestamps for the results.
- Use detection precision, recall, and mAP with training graphs. For OCR evaluation, compare recognized text with verified transcriptions and report exact-match accuracy.
- Skip SORT, vehicle detection, databases, and custom frontend frameworks. Use the local reference for ideas such as reading frames, cropping detections, and calling EasyOCR.

## Local setup

- Use the pinned packages in `requirements.txt` in a Python 3.13 virtual environment. On this laptop, the Anaconda Python executable is `C:\Users\HP\anaconda3\python.exe`.
- Follow the PyTorch installation comment in `requirements.txt` before installing the complete requirements. Verify CUDA with `python -c "import torch; print(torch.cuda.is_available())"` from the project environment before any GPU training.
