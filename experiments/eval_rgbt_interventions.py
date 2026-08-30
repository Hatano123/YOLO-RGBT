#!/usr/bin/env python3
"""Evaluate whether an RGBT detector uses meaningful RGB and thermal information.

Runs the same validation split with correct, zeroed, and deterministically shuffled
RGB/thermal inputs. An independently trained RGB model can optionally be evaluated
as an additional RGB-only condition.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER
from ultralytics.utils.metrics import DetMetrics, box_iou


CONDITIONS = ("correct", "ir_zero", "ir_shuffle", "rgb_zero", "rgb_shuffle")


def derangement(size: int, seed: int) -> list[int]:
    """Return a reproducible permutation with no fixed points (when size > 1)."""
    if size < 2:
        return list(range(size))
    rng = random.Random(seed)
    order = list(range(size))
    for _ in range(100):
        rng.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            return order
    # Guaranteed derangement, while retaining a seed-dependent offset.
    offset = rng.randrange(1, size)
    return [(i + offset) % size for i in range(size)]


def apply_intervention(image: torch.Tensor, mode: str, shuffled: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply an in-place RGBT intervention to a BCHW tensor and return it."""
    if mode == "correct":
        return image
    if mode == "ir_zero":
        image[:, 3:4].zero_()
    elif mode == "rgb_zero":
        image[:, :3].zero_()
    elif mode == "ir_shuffle":
        if shuffled is None:
            raise ValueError("ir_shuffle requires shuffled source images")
        image[:, 3:4] = shuffled[:, 3:4]
    elif mode == "rgb_shuffle":
        if shuffled is None:
            raise ValueError("rgb_shuffle requires shuffled source images")
        image[:, :3] = shuffled[:, :3]
    else:
        raise ValueError(f"Unknown intervention mode: {mode}")
    return image


class ThermalInterventionValidator(DetectionValidator):
    """Detection validator that intervenes on RGB or IR after preprocessing."""

    condition = "correct"
    intervention_seed = 0
    prediction_rows: list[dict]
    image_stats: list[dict]

    def init_metrics(self, model):
        super().init_metrics(model)
        self.prediction_rows = []
        self.image_stats = []
        self._shuffle_batch_index = 0

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if batch["img"].shape[1] != 4:
            raise ValueError(
                f"{self.condition!r} requires a 4-channel RGBT input, got {tuple(batch['img'].shape)}"
            )
        shuffled = None
        if self.condition.endswith("_shuffle"):
            # Batch-local derangement avoids self-pairs and preserves rectangular batch shapes.
            order = derangement(len(batch["img"]), self.intervention_seed + self._shuffle_batch_index)
            shuffled = batch["img"][order].clone()
            self._shuffle_batch_index += 1
        apply_intervention(batch["img"], self.condition, shuffled)
        return batch

    @staticmethod
    def _period(path: str, day_tokens: tuple[str, ...], night_tokens: tuple[str, ...]) -> str:
        text = str(path).lower()
        if any(token and token.lower() in text for token in night_tokens):
            return "night"
        if any(token and token.lower() in text for token in day_tokens):
            return "day"
        return "unknown"

    def update_metrics(self, preds, batch):
        before = {key: len(value) for key, value in self.stats.items()}
        super().update_metrics(preds, batch)
        day_tokens = tuple(getattr(self, "day_tokens", ("day",)))
        night_tokens = tuple(getattr(self, "night_tokens", ("night",)))
        for si, pred in enumerate(preds):
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred, pbatch) if len(pred) else pred
            path = str(batch["im_file"][si])
            period = self._period(path, day_tokens, night_tokens)
            confs = predn[:, 4].detach().cpu().tolist() if len(predn) else []
            self.image_stats.append(
                {
                    "image": path,
                    "period": period,
                    "detections": len(predn),
                    "mean_confidence": float(np.mean(confs)) if confs else 0.0,
                    "max_confidence": float(np.max(confs)) if confs else 0.0,
                }
            )
            for det in predn.detach().cpu().tolist():
                self.prediction_rows.append(
                    {
                        "image": path,
                        "period": period,
                        "x1": det[0], "y1": det[1], "x2": det[2], "y2": det[3],
                        "confidence": det[4], "class_id": int(det[5]),
                    }
                )
        # Tag the per-image metric entries appended by the parent. Validation data
        # normally has labels, so exactly one entry per image is produced.
        appended = len(self.stats["target_cls"]) - before["target_cls"]
        if appended:
            periods = [x["period"] for x in self.image_stats[-appended:]]
            if not hasattr(self, "stat_periods"):
                self.stat_periods = []
            self.stat_periods.extend(periods)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return
    names = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def class_rows(condition: str, validator: ThermalInterventionValidator) -> list[dict]:
    metric = validator.metrics.box
    result = []
    lookup = {int(c): i for i, c in enumerate(metric.ap_class_index)}
    for class_id, name in validator.names.items():
        i = lookup.get(int(class_id))
        result.append(
            {
                "condition": condition,
                "class_id": class_id,
                "class_name": name,
                "instances": int(validator.nt_per_class[class_id]),
                "precision": float(metric.p[i]) if i is not None else 0.0,
                "recall": float(metric.r[i]) if i is not None else 0.0,
                "AP50": float(metric.ap50[i]) if i is not None else 0.0,
                "AP50-95": float(metric.ap[i]) if i is not None else 0.0,
            }
        )
    return result


def period_rows(condition: str, validator: ThermalInterventionValidator) -> list[dict]:
    rows = []
    periods = getattr(validator, "stat_periods", [])
    for period in ("day", "night", "unknown"):
        selected = [i for i, value in enumerate(periods) if value == period]
        if not selected:
            continue
        stats = {key: torch.cat([values[i] for i in selected], 0).cpu().numpy() for key, values in validator.stats.items()}
        stats.pop("target_img", None)
        metrics = DetMetrics(names=validator.names)
        if len(stats["target_cls"]) and len(stats["tp"]):
            metrics.process(**stats)
        rows.append({"condition": condition, "period": period, "images": len(selected), **metrics.results_dict})
    return rows


def comparison_rows(baseline: list[dict], changed: list[dict], condition: str) -> list[dict]:
    """Greedily pair same-class detections and report localization/confidence change."""
    base_by_image, changed_by_image = defaultdict(list), defaultdict(list)
    for row in baseline:
        base_by_image[row["image"]].append(row)
    for row in changed:
        changed_by_image[row["image"]].append(row)
    output = []
    for image, base_dets in base_by_image.items():
        candidates = changed_by_image.get(image, [])
        used = set()
        for base in base_dets:
            valid = [i for i, det in enumerate(candidates) if i not in used and det["class_id"] == base["class_id"]]
            best_i, best_iou = None, 0.0
            if valid:
                a = torch.tensor([[base[k] for k in ("x1", "y1", "x2", "y2")]])
                b = torch.tensor([[candidates[i][k] for k in ("x1", "y1", "x2", "y2")] for i in valid])
                ious = box_iou(a, b)[0]
                pos = int(ious.argmax())
                best_i, best_iou = valid[pos], float(ious[pos])
                used.add(best_i)
            other = candidates[best_i] if best_i is not None else None
            output.append(
                {
                    "condition": condition, "image": image, "class_id": base["class_id"],
                    "baseline_confidence": base["confidence"],
                    "intervention_confidence": other["confidence"] if other else 0.0,
                    "confidence_delta": (other["confidence"] if other else 0.0) - base["confidence"],
                    "bbox_iou_vs_correct": best_iou, "matched": int(other is not None),
                }
            )
    return output


def summary_row(condition: str, validator: ThermalInterventionValidator) -> dict:
    """Return aggregate metrics with stable, human-readable column names."""
    results = validator.metrics.results_dict
    return {
        "condition": condition,
        "precision": float(results["metrics/precision(B)"]),
        "recall": float(results["metrics/recall(B)"]),
        "map50": float(results["metrics/mAP50(B)"]),
        "map50_95": float(results["metrics/mAP50-95(B)"]),
    }


def add_deltas(rows: list[dict]) -> None:
    """Add absolute and relative drops from the correct-input baseline."""
    correct = next(row for row in rows if row["condition"] == "correct")
    for row in rows:
        row["delta_map50"] = correct["map50"] - row["map50"]
        row["delta_map50_95"] = correct["map50_95"] - row["map50_95"]
        row["relative_drop_map50_95"] = (
            row["delta_map50_95"] / correct["map50_95"] if correct["map50_95"] else 0.0
        )


def log_comparison(rows: list[dict]) -> None:
    labels = {
        "correct": "correct", "ir_zero": "IR zero", "ir_shuffle": "IR shuffle",
        "rgb_zero": "RGB zero", "rgb_shuffle": "RGB shuffle", "rgb_only": "RGB only",
    }
    LOGGER.info("\nCondition       mAP50   mAP50-95   ΔmAP50-95")
    for row in rows:
        LOGGER.info(
            f"{labels.get(row['condition'], row['condition']):<14} "
            f"{row['map50']:.5f}   {row['map50_95']:.5f}     {row['delta_map50_95']:+.5f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgbt-model", required=True, help="Trained 4-channel RGBT .pt weights")
    parser.add_argument("--rgb-model", help="Optional independently trained RGB-only .pt weights (condition D)")
    parser.add_argument("--data", required=True, help="Dataset YAML shared by all conditions")
    parser.add_argument("--output", default="runs/rgbt_interventions")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.001, help="Low threshold recommended for AP and confidence analysis")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--pairs", nargs=2, default=["visible", "infrared"], metavar=("RGB", "THERMAL"))
    parser.add_argument("--day-token", action="append", default=["day"])
    parser.add_argument("--night-token", action="append", default=["night"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summary, classes, periods, all_predictions = [], [], [], {}

    jobs = [(name, args.rgbt_model, False) for name in CONDITIONS]
    if args.rgb_model:
        jobs.append(("rgb_only", args.rgb_model, True))
    for condition, weights, rgb in jobs:
        LOGGER.info(f"\n=== RGBT intervention: {condition} ===")
        model = YOLO(weights)
        validator = ThermalInterventionValidator(
            args={
                "model": weights, "data": args.data, "split": "val", "imgsz": args.imgsz,
                "batch": args.batch, "device": args.device, "workers": args.workers,
                "seed": args.seed, "conf": args.conf, "iou": args.iou,
                "use_simotm": "RGB" if rgb else "RGBT", "channels": 3 if rgb else 4,
                "pairs_rgb_ir": args.pairs, "plots": False, "verbose": True,
                "project": str(output / "ultralytics"), "name": condition, "exist_ok": True,
                "mode": "val",
            },
            _callbacks=model.callbacks,
        )
        validator.condition = "correct" if rgb else condition
        validator.intervention_seed = args.seed
        validator.day_tokens, validator.night_tokens = tuple(args.day_token), tuple(args.night_token)
        if rgb:
            validator.preprocess = lambda batch, _v=validator: DetectionValidator.preprocess(_v, batch)
        validator(model=model.model)
        images = validator.image_stats
        summary.append(summary_row(condition, validator))
        classes.extend(class_rows(condition, validator))
        periods.extend(period_rows(condition, validator))
        all_predictions[condition] = validator.prediction_rows
        write_csv(output / f"images_{condition}.csv", images)
        write_csv(output / f"predictions_{condition}.csv", validator.prediction_rows)

    add_deltas(summary)
    comparisons = []
    for condition, predictions in all_predictions.items():
        if condition != "correct":
            comparisons.extend(comparison_rows(all_predictions["correct"], predictions, condition))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "class_ap.csv", classes)
    write_csv(output / "day_night.csv", periods)
    write_csv(output / "bbox_confidence_changes.csv", comparisons)
    correct_map = summary[0]["map50_95"]
    by_condition = {row["condition"]: row for row in summary}
    dependencies = {
        "IR_zero_dependency": correct_map - by_condition["ir_zero"]["map50_95"],
        "IR_shuffle_dependency": correct_map - by_condition["ir_shuffle"]["map50_95"],
        "RGB_zero_dependency": correct_map - by_condition["rgb_zero"]["map50_95"],
        "RGB_shuffle_dependency": correct_map - by_condition["rgb_shuffle"]["map50_95"],
    }
    (output / "dependencies.json").write_text(
        json.dumps(dependencies, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / "run_config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    log_comparison(summary)
    LOGGER.info("Dependencies (correct mAP50-95 minus intervention):")
    for name, value in dependencies.items():
        LOGGER.info(f"  {name}: {value:.5f}")
    LOGGER.info(f"Saved intervention results to {output.resolve()}")


if __name__ == "__main__":
    main()
