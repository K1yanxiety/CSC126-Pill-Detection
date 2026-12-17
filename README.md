# Pill Detection with YOLOv8n

An individual CSC 126 final project that trains a one-class object detector (`pill`) and runs it on new student-captured images or video.

## Dataset

- **Dataset:** Pill Detection, version 4, by Mohamed Attia (Roboflow Universe)
- **Source:** https://universe.roboflow.com/mohamed-attia-e2mor/pill-detection-llp4r/dataset/4
- **License shown on dataset page:** Public Domain
- **Export format:** YOLOv8
- **Dataset size/splits:** 451 images total — 316 train, 90 validation, 45 test
- **Class:** `pill`
- **Image size:** 416 × 416 pixels

Download the ZIP from the dataset page and extract it so the dataset directory contains `train/images`, `train/labels`, `valid/images`, `valid/labels`, `test/images`, and `test/labels`. The Python script creates a Colab-friendly `data_colab.yaml` with these split paths and the single class. Do not commit the dataset ZIP, test photos, or trained weights to this repository.

**Dataset selection:** Selected from the class Google Sheet list; Keane Ambil entered as an individual.

## Environment

In Google Colab, select a GPU runtime (T4 if available), then install the project dependencies:

```python
%pip install ultralytics==8.4.232
```

The script uses PyTorch and Ultralytics YOLO. The `auto` device setting selects CUDA when available and otherwise uses CPU.

## Train

```bash
python pill_detection_yolov8.py train --dataset-dir /content/pill_dataset
```

Defaults: pretrained YOLOv8n, 30 epochs, 416-pixel images, batch size 16. The training-time augmentations are rotation (10 degrees), translation (0.1), scaling (0.2), horizontal/vertical flips (0.5), modest HSV variation, and no mosaic. The best checkpoint and training plots are saved under `/content/runs/detect/pill_yolov8n_30ep/`.

## Predict on new student-captured media

Upload new photos or a video to Colab, separate from the training data, and run:

```bash
python pill_detection_yolov8.py predict \
  --weights /content/runs/detect/pill_yolov8n_30ep/weights/best.pt \
  --source /content/student_test_images
```

Predictions are saved under `/content/runs/detect/pill_student_inference/`. You can set `--source` to a single image, video, or folder, and change the confidence threshold with `--conf`.

## Results and limitations

**Validation screenshot metrics:** Precision 98.9%; Recall 94.8%; mAP@50 96.8%; mAP@50–95 78.6%; inference 2.1 ms/image on Tesla T4. These values are transcribed from the 30-epoch run screenshot and should be presented as final only if this is the same checkpoint used for the five-photo inference demonstration. Checkpoint shown in the screenshot: `/content/runs/detect/pill_yolov8n_30ep/weights/best.pt`.

Five new captured photos were reviewed visually: 24 predicted pill detections for 26 visible pills, with two missed objects. This small demonstration is not a formal accuracy estimate. The model only detects a general `pill` object; it does not identify a medicine, dosage, or safety. Results can vary with object angle, lighting, background, color, size, and overlap.

## Files

- `pill_detection_yolov8.py` — dataset YAML preparation, training, and inference commands.
- `README.md` — setup, usage, dataset description, and result fields to complete.
