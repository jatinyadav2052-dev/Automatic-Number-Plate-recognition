# ANPR viva guide

## A one-minute explanation

Automatic Number Plate Recognition (ANPR) finds a vehicle's number plate and reads the characters on it. In this project, I upload an image or an MP4 in Streamlit. For video, OpenCV selects frames about two seconds apart. YOLOv8n predicts a rectangle around each plate. I crop each rectangle from the original image and use OpenCV to convert it to grayscale, enlarge small crops, improve local contrast, and pad the edges. EasyOCR uses CRAFT to find text regions and English Gen2 to read them. Streamlit shows the annotated image, plate crops for image uploads, text, and two confidence scores. I can export the results as a CSV.

## Which file does what?

| File | Job |
| --- | --- |
| [app.py](../app.py) | Runs the Streamlit page, handles uploads, samples video, caches the models, and displays and exports results. |
| [src/detect_plate.py](../src/detect_plate.py) | Decodes images, runs YOLOv8n, limits boxes to image boundaries, and saves annotated images and crops in its command-line mode. |
| [src/ocr_plate.py](../src/ocr_plate.py) | Crops detected plates, prepares them with OpenCV, runs EasyOCR, sorts and normalizes text, and can score verified transcriptions. |
| [src/train_detector.py](../src/train_detector.py) | Selects the lightweight subset, fine-tunes YOLOv8n, saves checkpoints and timing, and prepares local cache directories. |
| [src/evaluate_detector.py](../src/evaluate_detector.py) | Uses the saved detector on the cleaned test split. It records metrics, a confusion matrix, and the validation comparison. |
| [src/clean_detection_dataset.py](../src/clean_detection_dataset.py) | Applies the saved duplicate and annotation decisions, keeps related images together, and checks labels and split overlap. |

`src/__init__.py` marks `src` as a package. The root `main.py` is an empty setup-era placeholder. Launch the website with `app.py`.

## Know your numbers

The laptop's RTX 3050 completed five epochs in **329.59 seconds**. The training subset had **1,000 images**, with **200** for validation. The held-out test used **1,203 images** and took **59.78 seconds**. The trained class was `license_plate`.

| Detection metric | Validation | Test |
| --- | ---: | ---: |
| Precision | 96.84% | 95.54% |
| Recall | 93.03% | 94.18% |
| mAP50 | 96.36% | 96.65% |
| mAP50–95 | 60.50% | 59.95% |

These scores describe plate-box predictions. The app also shows a confidence value for each predicted box and an EasyOCR confidence for each successful reading. The OCR review records zero verified transcriptions, so the project has no measured OCR accuracy. [Training summary](../output/runs/yolov8n_small/training_summary.json) · [Test results](../output/evaluation/test/metrics.json) · [OCR summary](../output/ocr/evaluation/summary.json)

## 28 viva questions and short answers

1. **What is ANPR?** It stands for Automatic Number Plate Recognition. It locates a plate in an image and reads its characters.
2. **Why did you choose YOLOv8n?** The nano model is small and fast enough for a laptop. It predicts bounding boxes and confidence scores in one forward pass.
3. **What is transfer learning?** It starts training from a model that already learned useful visual features. We fine-tuned the pretrained YOLOv8n on our license plate boxes.
4. **What is an epoch?** One pass through the training subset. This project completed five epochs.
5. **What is a batch?** The images processed together in one training step. We used four to fit the laptop GPU's memory.
6. **What does the 416 image size mean?** The detector resizes and pads inputs for its configured inference size. We crop from the original image, which retains the source detail.
7. **What is a bounding box?** A rectangle around a plate. Our inference code represents it with left, top, right, and bottom pixel positions.
8. **How is a box stored in a YOLO label?** Each line stores the class ID, center x, center y, width, and height. The final four values are fractions of the image dimensions.
9. **What is IoU?** Intersection over Union divides the shared area of two boxes by their combined area. Two identical boxes have IoU 1.
10. **What is precision?** The share of predicted plates counted as correct. Extra boxes, such as a box around a watermark, reduce precision.
11. **What is recall?** The share of annotated plates found by the detector. Missed plates reduce recall.
12. **What is mAP50?** It summarizes average precision using 0.50 IoU to match predictions to labels. With one class, the mean is over that one class.
13. **What is mAP50–95?** It averages AP at ten IoU thresholds from 0.50 to 0.95. Tight matching exposes localization errors that pass the 0.50 threshold.
14. **Why keep training, validation, and test separate?** Training updates model weights, validation helps select the checkpoint, and the held-out test measures the selected detector on a separate split.
15. **Why clean the dataset before training?** Identical or related images across splits can inflate results. We removed confirmed pixel duplicates and grouped confirmed related images. Seventeen uncertain pairs and incomplete scene IDs remain documented.
16. **Which datasets did you use?** Roboflow supplied scene images with detection boxes. Kaggle supplied separate OCR crops for manual review. Filename text is a candidate transcription that needs verification.
17. **How does OpenCV prepare the crop?** It converts the crop to grayscale, enlarges short crops, improves local contrast with CLAHE, and adds an edge border.
18. **What does CLAHE do?** It adjusts contrast in small areas while limiting how much each area changes. That can help when one half of a plate is darker.
19. **What is EasyOCR?** It is a library that finds regions of text in images and recognizes the characters in those regions using pretrained models.
20. **What is the difference between CRAFT and English Gen2?** CRAFT locates text regions inside a plate crop. English Gen2 reads letters and digits from those regions.
21. **How are multiple text fragments combined?** The code groups fragments by vertical position, reads rows from top to bottom and fragments left to right, then uppercases and keeps letters and digits.
22. **What is the difference between detection confidence and OCR confidence?** Detection confidence scores how strongly YOLO favors a plate box. OCR confidence summarizes how strongly EasyOCR favors its recognized fragments.
23. **How would you measure OCR accuracy?** Compare each normalized prediction with a verified human transcription. Divide the number of exact matches by the number scored. The current review has no verified transcriptions.
24. **What is Streamlit?** It turns a Python script into a local browser interface. It provides the upload controls, images, table, and CSV button.
25. **What is CUDA?** CUDA lets PyTorch run suitable computations on an NVIDIA GPU. This can speed up training and inference. The website can use CPU when CUDA is unavailable.
26. **Why cache the models and sample video frames?** Caching avoids reloading the weights after each widget interaction. Sampling about every two seconds reduces video work, though brief appearances can be missed.
27. **How does the app handle several plates, no plate, and invalid data?** It processes each box as its own crop and row, reports a no-plate status when there is no box, and shows a readable error when it cannot decode a file.
28. **What would you improve first?** Verify the OCR crop transcriptions, then test short real driving clips and collect more background-only examples with known scene IDs.

## Demonstrate it

Launch the local website, run a single-plate image and a multi-plate image at confidence 0.25, then export the table. Use the crops to explain where the characters came from. Finish with the no-plate case. If you have a short vehicle clip, use video mode to show where the frame numbers come from. [Launch and sample files](../README.md#manual-demo-for-the-viva)
