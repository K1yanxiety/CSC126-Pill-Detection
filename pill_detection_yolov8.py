"""Train and run inference with the YOLOv8n pill detector.

Example (Google Colab):
    python pill_detection_yolov8.py train --dataset-dir /content/pill_dataset
    python pill_detection_yolov8.py predict \\
        --weights /content/runs/detect/pill_yolov8n_30ep/weights/best.pt \\
        --source /content/student_test_images

The dataset ZIP, captured test photos, and trained weights are not included here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def prepare_dataset_yaml(dataset_dir: Path) -> Path:
    """Create a Colab-friendly YOLO YAML after checking the exported folders."""
    split_dirs = {
        "train": dataset_dir / "train" / "images",
        "val": dataset_dir / "valid" / "images",
        "test": dataset_dir / "test" / "images",
    }
    missing = [str(path) for path in split_dirs.values() if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Dataset split folder(s) not found. Extract the Roboflow YOLOv8 ZIP "
            f"to {dataset_dir}. Missing: {', '.join(missing)}"
        )

    yaml_path = dataset_dir / "data_colab.yaml"
    yaml_path.write_text(
        f"path: {dataset_dir.resolve()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "nc: 1\n"
        "names: ['pill']\n",
        encoding="utf-8",
    )
    return yaml_path


def train_model(
    dataset_dir: Path,
    project_dir: Path,
    epochs: int = 30,
    image_size: int = 416,
    batch_size: int = 16,
    device: str = "auto",
) -> Path:
    """Fine-tune pretrained YOLOv8n and return the best checkpoint path."""
    data_yaml = prepare_dataset_yaml(dataset_dir)
    selected_device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=selected_device,
        workers=2,
        plots=True,
        project=str(project_dir),
        name="pill_yolov8n_30ep",
        exist_ok=True,
        degrees=10,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.01,
        hsv_s=0.2,
        hsv_v=0.2,
        mosaic=0.0,
    )

    best_weights = project_dir / "pill_yolov8n_30ep" / "weights" / "best.pt"
    if not best_weights.is_file():
        raise FileNotFoundError(f"Training finished without the expected checkpoint: {best_weights}")
    print(f"Best checkpoint: {best_weights}")
    return best_weights


def run_inference(
    weights: Path,
    source: Path,
    output_dir: Path,
    image_size: int = 416,
    confidence: float = 0.25,
    device: str = "auto",
) -> None:
    """Run pill detection on unseen student-captured images or video."""
    if not weights.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Inference source not found: {source}")

    selected_device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    model = YOLO(str(weights))
    model.predict(
        source=str(source),
        imgsz=image_size,
        conf=confidence,
        device=selected_device,
        save=True,
        project=str(output_dir),
        name="pill_student_inference",
        exist_ok=True,
    )
    print(f"Prediction images/video saved under: {output_dir / 'pill_student_inference'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLOv8n pill detection project")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the detector")
    train_parser.add_argument("--dataset-dir", type=Path, default=Path("/content/pill_dataset"))
    train_parser.add_argument("--project-dir", type=Path, default=Path("/content/runs/detect"))
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--imgsz", type=int, default=416)
    train_parser.add_argument("--batch", type=int, default=16)
    train_parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as 0")

    predict_parser = subparsers.add_parser("predict", help="run inference on new media")
    predict_parser.add_argument("--weights", type=Path, required=True)
    predict_parser.add_argument("--source", type=Path, required=True, help="image, video, or folder")
    predict_parser.add_argument("--output-dir", type=Path, default=Path("/content/runs/detect"))
    predict_parser.add_argument("--imgsz", type=int, default=416)
    predict_parser.add_argument("--conf", type=float, default=0.25)
    predict_parser.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as 0")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        train_model(args.dataset_dir, args.project_dir, args.epochs, args.imgsz, args.batch, args.device)
    else:
        run_inference(args.weights, args.source, args.output_dir, args.imgsz, args.conf, args.device)


if __name__ == "__main__":
    main()
