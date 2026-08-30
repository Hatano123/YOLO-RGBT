"""Prepare the raw M3FD archive, train YOLO11 RGBT, and run symmetric interventions."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


CLASS_NAMES = ("People", "Car", "Bus", "Lamp", "Motorcycle", "Truck")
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
        labels.append(
            f"{CLASS_TO_ID[name]} "
            f"{(xmin + xmax) / (2 * width):.8f} {(ymin + ymax) / (2 * height):.8f} "
            f"{(xmax - xmin) / width:.8f} {(ymax - ymin) / height:.8f}"
        )
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")


def prepare_dataset(dataset_root: Path, seed: int = 0, val_fraction: float = 0.2) -> Path:
    visible = dataset_root / "Vis"
    infrared = dataset_root / "Ir"
    annotations = dataset_root / "Annotation"
    for path in (visible, infrared, annotations):
        if not path.is_dir():
            raise FileNotFoundError(f"Expected M3FD directory is missing: {path}")

    identifiers = sorted(path.stem for path in annotations.glob("*.xml"))
    if not identifiers:
        raise RuntimeError(f"No XML annotations found in {annotations}")
    random.Random(seed).shuffle(identifiers)
    val_count = round(len(identifiers) * val_fraction)
    val_ids = set(identifiers[:val_count])
    prepared = dataset_root / "m3fd_yolo"

    counts = {"train": 0, "val": 0}
    for identifier in identifiers:
        split = "val" if identifier in val_ids else "train"
        rgb_source = visible / f"{identifier}.png"
        ir_source = infrared / f"{identifier}.png"
        xml_source = annotations / f"{identifier}.xml"
        missing = [path for path in (rgb_source, ir_source, xml_source) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing M3FD pair for {identifier}: {missing}")
        link_or_copy(rgb_source, prepared / "visible" / split / rgb_source.name)
        link_or_copy(ir_source, prepared / "infrared" / split / ir_source.name)
        convert_annotation(xml_source, prepared / "visible" / split / f"{identifier}.txt")
        counts[split] += 1

    yaml_path = prepared / "m3fd-rgbt.yaml"
    yaml_path.write_text(
        f"path: {prepared}\n"
        "train: visible/train\n"
        "val: visible/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)!r}\n",
        encoding="utf-8",
    )
    print(f"[INFO] prepared M3FD: {counts['train']} train, {counts['val']} val", flush=True)
    return yaml_path


def main() -> None:
    dataset_root = Path(os.environ["DATASET_ROOT"]).resolve()
    seed = int(os.environ.get("SEED", "0"))
    data_yaml = prepare_dataset(dataset_root, seed=seed)

    from ultralytics import YOLO

    model = YOLO("ultralytics/cfg/models/11-RGBT/yolo11-RGBT-midfusion.yaml")
    model.train(
        data=str(data_yaml), cache=False, imgsz=int(os.environ.get("IMGSZ", "640")),
        epochs=int(os.environ.get("EPOCHS", "300")), batch=int(os.environ.get("BATCH_SIZE", "16")),
        close_mosaic=10, workers=int(os.environ.get("WORKERS", "4")), device="0",
        optimizer="SGD", seed=seed, deterministic=True, use_simotm="RGBT", channels=4,
        project="runs/M3FD", name="M3FD-yolo11n-RGBT-midfusion",
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training finished without best weights: {best}")
    del model

    output = Path("runs/M3FD/M3FD-yolo11n-RGBT-midfusion-interventions")
    subprocess.run(
        [
            sys.executable, "-u", "experiments/eval_rgbt_interventions.py",
            "--rgbt-model", str(best), "--data", str(data_yaml), "--output", str(output),
            "--imgsz", os.environ.get("IMGSZ", "640"), "--batch", os.environ.get("BATCH_SIZE", "16"),
            "--device", "0", "--workers", os.environ.get("WORKERS", "4"),
            "--seed", str(seed), "--pairs", "visible", "infrared",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
