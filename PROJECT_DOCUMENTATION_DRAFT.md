# Pill Detection Using YOLOv8n
## Short Documentation — Final Draft

**Student:** Keane Jon D. Ambil  
**Course:** CSC 126 – Graphics and Visual Computing  
**Project type:** Individual  
**Date:** December 18, 2026

> **Remaining before submission:** Include readable training/validation graphs in the documentation or video, then review the video and submit its YouTube link. Metrics below are transcribed from the 30-epoch Tesla T4 validation screenshot shared in this project.

## 1. Project and dataset

This project trains an object-detection model to locate pills in images. The model detects one general class, `pill`; it does not identify a medicine, read its dosage, or determine whether it is safe.

I used **Pill Detection, version 4**, by Mohamed Attia on Roboflow Universe: [dataset page](https://universe.roboflow.com/mohamed-attia-e2mor/pill-detection-llp4r/dataset/4). The dataset page lists the license as **Public Domain**. The downloaded YOLOv8 export contains **451 images**: 316 training, 90 validation, and 45 test images, with one class named `pill`.

**Project option and availability check:**  
I selected Pill Detection from the dataset list in the class Google Sheet and entered my name as Keane Ambil, working individually.

## 2. Dataset preparation

I downloaded the version 4 dataset as a ZIP in YOLOv8 format and extracted it to `/content/pill_dataset`. The export has separate `train`, `valid`, and `test` folders, each with image and label subfolders, and a YAML configuration file. The project YAML points to the three image folders and defines `nc: 1` and `names: ['pill']`. Each YOLO label line contains a class index and normalized bounding-box coordinates.

The exported version is resized to 416 × 416 pixels and uses one class, `pill`. I used the provided bounding-box labels; I did not manually relabel the images. I did not create additional offline-augmented images. During training, I enabled modest variations in angle, position, scale, brightness/color, and horizontal/vertical flipping so the model could see pills under varied appearances. Mosaic augmentation was disabled. These settings were intended to improve robustness to changes in pill position, orientation, and lighting while keeping the task and labels consistent.

## 3. Model and training procedure

I used **YOLOv8n**, the nano variant. It is a reasonable choice for this small dataset and a free Google Colab T4 GPU because it is lightweight and trains and runs inference relatively quickly.

Training used the pretrained `yolov8n.pt` weights for **30 epochs**, with an image size of **416 × 416**, batch size **16**, and the T4 GPU. The training code loads the dataset YAML and calls Ultralytics `model.train(...)`. The final selected checkpoint is `best.pt`, saved in the training run’s `weights` folder. I also recorded the code execution and the results walkthrough.

**Software/runtime:** Ultralytics 8.4.232; Google Colab; NVIDIA Tesla T4.  
**Final run folder/path:** `/content/runs/detect/pill_yolov8n_30ep`  
**Checkpoint path:** `/content/runs/detect/pill_yolov8n_30ep/weights/best.pt`

## 4. Validation results

The values below are transcribed from the 30-epoch run screenshot, which shows the validation summary and checkpoint path. Use this run as the final result only if it is the same checkpoint used for the five-photo inference demonstration. Include a readable screenshot of the validation summary and the training/validation graphs in the report or accompanying submission.

| Measure | Final retrained run |
|---|---:|
| Precision | 98.9% |
| Recall | 94.8% |
| mAP@50 | 96.8% |
| mAP@50–95 | 78.6% |
| Inference speed | 2.1 ms/image (Tesla T4; inference timing) |

**Interpretation:** On the validation set, precision of 98.9% means most predicted pill boxes matched labeled pills, while recall of 94.8% means the model found most labeled pills. The mAP scores summarize detection quality across confidence thresholds (mAP@50 uses a 50% box-overlap threshold; mAP@50–95 averages stricter overlap thresholds). The reported inference time was 2.1 ms per image on the Tesla T4. These validation results do not guarantee the same performance on every new photo.

## 5. Test on new student-captured photos

After training, I tested the final model on **five new photos that I captured**, separate from the dataset used for training. I displayed each original photo beside its prediction image and reviewed the visible pills, predicted boxes, and confidence scores.

Across these five photos, my visual count was **26 visible pills** and the model produced **24 detections**. Three photos had all visible pills detected. In two photos, one pill was missed in each: a red capsule in a mixed-color scene and a tan tablet photographed edge-on. I did not see an obvious extra detection in the displayed examples. The detected confidence values shown ranged from about **36.3% to 91.8%**. These are a small informal demonstration, not a formal test-set accuracy calculation.

This suggests the model can locate many pills in these sample scenes, but its performance can change with orientation, lighting, background, color, size, and overlap. A confidence score expresses confidence in the `pill` class; it does not identify a drug or indicate safety. The missed examples show that the model can fail, especially when an object’s appearance or angle differs from the examples it learned from.

## 6. Deliverables and final checks

- [x] Student name, individual status, dataset selection source, and validation metrics are recorded from the information and screenshots provided.
- [x] Clean Python code with model training and inference is in the project GitHub repository.
- [ ] Add/show readable, labeled training and validation graphs in the video or report. The video should be no longer than 20 minutes, show dataset structure/YAML/labels, training settings, validation metrics, predictions on the five new photos, and identify you as the individual student.
- [ ] Upload the video to YouTube as **Public** or **Unlisted**, then submit the YouTube link in the class Google Sheet by **December 20, 2026, 11:59 PM**. Submit the link, not the video file.
- [ ] Keep the dataset source, license, project-option availability confirmation, final checkpoint, metrics screenshot, graphs, and prediction examples together for the submission/record.
