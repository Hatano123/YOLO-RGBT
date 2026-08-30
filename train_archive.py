"""Prepare the archived FLIR aligned dataset and train YOLO11 RGBT."""

from __future__ import annotations

import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

CLASS_NAMES = ("person", "car", "bicycle")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def convert_annotation(xml_path: Path, label_path: Path) -> None:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing image size in {xml_path}")
    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}")

    labels: list[str] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "")
        if name not in CLASS_TO_ID or obj.findtext("difficult", "0") == "1":
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xmin = max(0.0, min(width, float(box.findtext("xmin", "0"))))
        xmax = max(0.0, min(width, float(box.findtext("xmax", "0"))))
        ymin = max(0.0, min(height, float(box.findtext("ymin", "0"))))
        ymax = max(0.0, min(height, float(box.findtext("ymax", "0"))))
        if xmax <= xmin or ymax <= ymin:
            continue
        x_center = (xmin + xmax) / (2.0 * width)
        y_center = (ymin + ymax) / (2.0 * height)
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        labels.append(
            f"{CLASS_TO_ID[name]} {x_center:.8f} {y_center:.8f} {box_width:.8f} {box_height:.8f}"
        )

    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")


def prepare_dataset(dataset_root: Path) -> Path:
    source = dataset_root / "align"
    prepared = dataset_root / "flir_yolo"
    if not source.is_dir():
        raise FileNotFoundError(f"Expected archive directory is missing: {source}")

    splits = {
        "train": source / "align_train.txt",
        "val": source / "align_validation.txt",
    }
    total = 0
    for split, split_file in splits.items():
        identifiers = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        for identifier in identifiers:
            prefix = identifier.removesuffix("_PreviewData")
            visible_source = source / "JPEGImages" / f"{prefix}_RGB.jpg"
            infrared_source = source / "JPEGImages" / f"{prefix}_PreviewData.jpeg"
            xml_source = source / "Annotations" / f"{prefix}_PreviewData.xml"
            missing = [path for path in (visible_source, infrared_source, xml_source) if not path.is_file()]
            if missing:
                raise FileNotFoundError(f"Missing source files for {identifier}: {missing}")

            output_name = f"{prefix}.jpg"
            link_or_copy(visible_source, prepared / "visible" / split / output_name)
            link_or_copy(infrared_source, prepared / "infrared" / split / output_name)
            convert_annotation(xml_source, prepared / "visible" / split / f"{prefix}.txt")
            total += 1
        print(f"[INFO] prepared {len(identifiers)} {split} pairs", flush=True)

    yaml_path = prepared / "flir-rgbt.yaml"
    yaml_path.write_text(
        f"path: {prepared}\n"
        "train: visible/train\n"
        "val: visible/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)!r}\n",
        encoding="utf-8",
    )
    print(f"[INFO] prepared {total} pairs in {prepared}", flush=True)
    return yaml_path


def main() -> None:
    dataset_root = Path(os.environ["DATASET_ROOT"]).resolve()
    data_yaml = prepare_dataset(dataset_root)

    from ultralytics import YOLO

    epochs = int(os.environ.get("EPOCHS", "300"))
    batch = int(os.environ.get("BATCH_SIZE", "16"))
    workers = int(os.environ.get("WORKERS", "4"))
    model = YOLO("ultralytics/cfg/models/11-RGBT/yolo11n-RGBT-midfusion.yaml")
    model.train(
        data=str(data_yaml),
        cache=False,
        imgsz=640,
        epochs=epochs,
        batch=batch,
        close_mosaic=10,
        workers=workers,
        device="0",
        optimizer="SGD",
        use_simotm="RGBT",
        channels=4,
        project="runs/FLIR",
        name="FLIR-yolo11n-RGBT-midfusion",
    )


if __name__ == "__main__":
    main()
