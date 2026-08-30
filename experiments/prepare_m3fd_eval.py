"""Extract the deterministic M3FD validation split from an archive."""

from __future__ import annotations

import argparse
import random
import tempfile
import zipfile
from pathlib import Path

from train_m3fd_archive import CLASS_NAMES, convert_annotation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()

    output = args.output.resolve()
    visible = output / "visible" / "val"
    infrared = output / "infrared" / "val"
    visible.mkdir(parents=True, exist_ok=True)
    infrared.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.archive) as archive:
        ids = sorted(
            Path(name).stem
            for name in archive.namelist()
            if name.startswith("Annotation/") and name.endswith(".xml")
        )
        random.Random(args.seed).shuffle(ids)
        val_ids = ids[: round(len(ids) * 0.2)]
        with tempfile.TemporaryDirectory() as temporary:
            xml_path = Path(temporary) / "annotation.xml"
            for index, identifier in enumerate(val_ids, 1):
                for source_dir, destination in (("Vis", visible), ("Ir", infrared)):
                    member = f"{source_dir}/{identifier}.png"
                    with archive.open(member) as source, (destination / f"{identifier}.png").open("wb") as target:
                        while chunk := source.read(1024 * 1024):
                            target.write(chunk)
                xml_path.write_bytes(archive.read(f"Annotation/{identifier}.xml"))
                convert_annotation(xml_path, visible / f"{identifier}.txt")
                if index % 100 == 0:
                    print(f"[INFO] extracted {index}/{len(val_ids)} validation pairs", flush=True)

    yaml_path = output / "m3fd-rgbt.yaml"
    yaml_path.write_text(
        f"path: {output}\n"
        "train: visible/val\n"
        "val: visible/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {list(CLASS_NAMES)!r}\n",
        encoding="utf-8",
    )
    print(f"[INFO] durable M3FD validation dataset: {yaml_path}", flush=True)


if __name__ == "__main__":
    main()
