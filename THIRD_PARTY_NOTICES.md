# Third-party notices

Jatin Yadav’s original ANPR code is licensed under GNU AGPL version 3. The upstream software, datasets, and model assets below retain their own terms. The Python dependencies are installed separately and carry their upstream license notices. [Project license](LICENSE) · [Official Free Software Foundation text](https://ftp.gnu.org/pub/gnu/Licenses/agpl-3.0.txt)

## Software and model credits

- **Ultralytics and contributors** provide YOLOv8n and the Ultralytics inference and training library. Ultralytics publishes the starter model under AGPL-3.0 and applies that license by default to models fine-tuned with its training code. Keep the upstream license and notices with any redistribution to which they apply. [Ultralytics source license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) · [YOLOv8 model card](https://huggingface.co/Ultralytics/YOLOv8) · [Ultralytics licensing guidance](https://www.ultralytics.com/license)
- **Jaided AI and the EasyOCR contributors** provide the OCR library under Apache-2.0. EasyOCR uses the CRAFT text detector and English Gen2 recognizer. The CRAFT implementation carries the notice **Copyright (c) 2019-present NAVER Corp.** and uses the MIT license. Setup downloads the CRAFT and English Gen2 weights from JaidedAI’s official release archives. [EasyOCR license](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/LICENSE) · [CRAFT notice in EasyOCR](https://github.com/JaidedAI/EasyOCR/blob/v1.7.2/easyocr/craft.py) · [Original CRAFT implementation](https://github.com/clovaai/CRAFT-pytorch) · [EasyOCR Model Hub](https://www.jaided.ai/easyocr/modelhub/)
- **Computer Vision Engineer (`computervisioneng`) and contributors** provide the original ANPR reference project under AGPL-3.0. This project used it as a reference for the detection and OCR workflow. [Original repository and license](https://github.com/computervisioneng/automatic-number-plate-recognition-python-yolov8)

## Dataset credits

**Roboflow Universe Projects** published *License Plate Recognition*, v1 `raw-images`, under its listed CC BY 4.0 license. The ANPR project reviewed duplicate images and annotations, excluded flagged images, reassigned related images to avoid split leakage, and sampled the resulting splits for detector training. [Roboflow v1 export](https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The export’s attribution file credits the following upstream projects. The links identify the credited sources, and the verified listing terms are included where available.

- CarPlates2, *LicensePlate_v2*, listed as Public Domain. [Source](https://universe.roboflow.com/carplates2/licenseplate_v2)
- Alfonso Blanco Garcia, *LicensePlateImage ThresholdFiltered*, listed as Public Domain. Its description credits images obtained via Roboflow and annotations generated using the linked YOLOv5 project. The original image-rights chain is unclear. [Source](https://universe.roboflow.com/a-stx8a/licenseplateimage_thresholdfiltered---roboflow) · [YOLOv5 reference](https://github.com/ashok426/Vehicle-number-plate-recognition-YOLOv5)
- Augmented Startups, *Vehicle Registration Plates*, listed as CC BY 4.0. [Source](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk)
- Xavier Jimenez, *Placas*. The upstream license could not be verified. [Source](https://universe.roboflow.com/xavier-jimenez/placas-stcpz)
- YOLO Training, *YOLO Training*. The upstream license could not be verified. [Source](https://universe.roboflow.com/yolo-training-jaqog/yolo-training-wis72)
- Abdullahi Ayantayo, *Car License Plate*, listed as CC BY 4.0. [Source](https://universe.roboflow.com/abdullahi-ayantayo/car-license-plate-eosye)

**UmAr (`umar1103`)** published *Indian License Plate Images* on Kaggle, listed under CC BY 4.0. This project uses it for a separate OCR review sample. Filename text is treated as a candidate transcription for manual verification. The YOLO detector was trained on the Roboflow data above. [Kaggle dataset](https://www.kaggle.com/datasets/umar1103/final-licence) · [Kaggle license metadata](https://api.kaggle.com/v1/datasets/view/umar1103/final-licence)
