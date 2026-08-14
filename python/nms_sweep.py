#!/usr/bin/env python3
"""Quantitative and visual NMS threshold sweep for VisDrone.

The ONNX model is executed only once per image.  Its raw output is then passed
through every confidence/IoU configuration, which keeps the comparison fair and
avoids repeating model inference six times.

The reported precision/recall are measured at the configured confidence gate
and a matching IoU of 0.50.  mAP50 and mAP50-95 use 101-point interpolated AP.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    import cv2
except ModuleNotFoundError:  # Allows metric/NMS self-test on minimal environments.
    cv2 = None

from postprocess import NmsConfig, decode_and_nms


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
VISDRONE_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor",
]


@dataclass(frozen=True)
class SweepConfig:
    name: str
    conf: float
    small_conf: float
    small_area: float
    iou: float
    max_det: int
    num_classes: int

    def nms_config(self) -> NmsConfig:
        return NmsConfig(
            conf=self.conf,
            small_conf=self.small_conf,
            small_area=self.small_area,
            iou=self.iou,
            max_det=self.max_det,
            num_classes=self.num_classes,
        )


@dataclass
class Prediction:
    image_id: str
    cls: int
    score: float
    box: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep area-adaptive confidence and NMS IoU on VisDrone val."
    )
    parser.add_argument("--onnx", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--conf-values", type=float, nargs="+", default=[0.05, 0.15, 0.25])
    parser.add_argument("--iou-values", type=float, nargs="+", default=[0.45, 0.70])
    parser.add_argument("--small-conf", type=float, default=0.05)
    parser.add_argument("--small-area", type=float, default=32.0 * 32.0)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="0 means all images")
    parser.add_argument("--visual-count", type=int, default=3)
    parser.add_argument(
        "--visual-images", type=Path, nargs="*", default=None,
        help="Specific representative images; otherwise the first visual-count images are used.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("../results/nms_sweep"))
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def infer_labels_dir(images: Path) -> Path:
    parts = list(images.parts)
    indices = [i for i, value in enumerate(parts) if value == "images"]
    if indices:
        parts[indices[-1]] = "labels"
        return Path(*parts)
    return images.parent.parent / "labels" / images.name


def list_images(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(path for path in root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def letterbox(image: np.ndarray, imgsz: int) -> tuple[np.ndarray, float, int, int]:
    """Ultralytics-compatible centered square letterbox."""
    height, width = image.shape[:2]
    ratio = min(imgsz / height, imgsz / width)
    new_width = int(round(width * ratio))
    new_height = int(round(height * ratio))
    pad_w = (imgsz - new_width) / 2.0
    pad_h = (imgsz - new_height) / 2.0
    if (new_width, new_height) != (width, height):
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    if padded.shape[:2] != (imgsz, imgsz):
        raise RuntimeError(f"letterbox produced {padded.shape[:2]}, expected {(imgsz, imgsz)}")
    return padded, ratio, left, top


def to_nchw(padded_bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def load_yolo_labels(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    classes: list[int] = []
    boxes: list[list[float]] = []
    if path.exists():
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            values = line.split()
            if len(values) < 5:
                raise ValueError(f"bad YOLO label at {path}:{line_number}: {line!r}")
            cls, cx, cy, bw, bh = map(float, values[:5])
            classes.append(int(cls))
            boxes.append([
                (cx - bw / 2.0) * width,
                (cy - bh / 2.0) * height,
                (cx + bw / 2.0) * width,
                (cy + bh / 2.0) * height,
            ])
    box_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    class_array = np.asarray(classes, dtype=np.int64)
    return box_array, class_array


def unscale_boxes(boxes: np.ndarray, ratio: float, left: int, top: int,
                  width: int, height: int) -> np.ndarray:
    result = boxes.astype(np.float32, copy=True)
    result[:, [0, 2]] = (result[:, [0, 2]] - left) / ratio
    result[:, [1, 3]] = (result[:, [1, 3]] - top) / ratio
    result[:, [0, 2]] = np.clip(result[:, [0, 2]], 0, width)
    result[:, [1, 3]] = np.clip(result[:, [1, 3]], 0, height)
    return result


def box_iou(one: np.ndarray, many: np.ndarray) -> np.ndarray:
    if len(many) == 0:
        return np.empty((0,), dtype=np.float32)
    x1 = np.maximum(one[0], many[:, 0])
    y1 = np.maximum(one[1], many[:, 1])
    x2 = np.minimum(one[2], many[:, 2])
    y2 = np.minimum(one[3], many[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_one = max(0.0, float(one[2] - one[0])) * max(0.0, float(one[3] - one[1]))
    area_many = np.clip(many[:, 2] - many[:, 0], 0, None) * np.clip(
        many[:, 3] - many[:, 1], 0, None
    )
    union = area_one + area_many - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_class(
    predictions: list[Prediction],
    gt_by_image: dict[str, np.ndarray],
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    predictions = sorted(predictions, key=lambda item: item.score, reverse=True)
    matched = {image_id: np.zeros(len(boxes), dtype=bool) for image_id, boxes in gt_by_image.items()}
    tp = np.zeros(len(predictions), dtype=np.float64)
    fp = np.zeros(len(predictions), dtype=np.float64)
    for index, prediction in enumerate(predictions):
        gt_boxes = gt_by_image.get(prediction.image_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fp[index] = 1.0
            continue
        overlaps = box_iou(prediction.box, gt_boxes)
        overlaps[matched[prediction.image_id]] = -1.0
        best = int(overlaps.argmax())
        if overlaps[best] >= threshold:
            tp[index] = 1.0
            matched[prediction.image_id][best] = True
        else:
            fp[index] = 1.0
    total_gt = sum(len(boxes) for boxes in gt_by_image.values())
    return tp, fp, total_gt


def interpolated_ap(tp: np.ndarray, fp: np.ndarray, total_gt: int) -> float:
    if total_gt == 0 or len(tp) == 0:
        return 0.0
    tp_cumulative = np.cumsum(tp)
    fp_cumulative = np.cumsum(fp)
    recall = tp_cumulative / total_gt
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    recall_points = np.linspace(0.0, 1.0, 101)
    return float(np.trapezoid(np.interp(recall_points, mrec, mpre), recall_points))


def evaluate(
    predictions: list[Prediction],
    ground_truth: dict[str, tuple[np.ndarray, np.ndarray]],
    num_classes: int,
) -> dict[str, float | int]:
    thresholds = np.arange(0.50, 0.96, 0.05)
    aps: list[list[float]] = []
    class_precision: list[float] = []
    class_recall: list[float] = []
    micro_tp = micro_fp = micro_gt = 0.0
    classes_with_gt = 0

    for cls in range(num_classes):
        class_predictions = [prediction for prediction in predictions if prediction.cls == cls]
        class_gt = {
            image_id: boxes[classes == cls]
            for image_id, (boxes, classes) in ground_truth.items()
        }
        total_gt = sum(len(boxes) for boxes in class_gt.values())
        if total_gt == 0:
            continue
        classes_with_gt += 1
        class_ap: list[float] = []
        for threshold in thresholds:
            tp, fp, gt_count = match_class(class_predictions, class_gt, float(threshold))
            class_ap.append(interpolated_ap(tp, fp, gt_count))
            if abs(threshold - 0.50) < 1e-9:
                tp_count, fp_count = float(tp.sum()), float(fp.sum())
                precision = tp_count / max(tp_count + fp_count, 1e-12)
                recall = tp_count / max(gt_count, 1)
                class_precision.append(precision)
                class_recall.append(recall)
                micro_tp += tp_count
                micro_fp += fp_count
                micro_gt += gt_count
        aps.append(class_ap)

    ap_array = np.asarray(aps, dtype=np.float64)
    precision_macro = float(np.mean(class_precision)) if class_precision else 0.0
    recall_macro = float(np.mean(class_recall)) if class_recall else 0.0
    precision_micro = micro_tp / max(micro_tp + micro_fp, 1e-12)
    recall_micro = micro_tp / max(micro_gt, 1.0)
    f1_macro = 2 * precision_macro * recall_macro / max(precision_macro + recall_macro, 1e-12)
    return {
        "precision_macro_at_iou50": precision_macro,
        "recall_macro_at_iou50": recall_macro,
        "f1_macro_at_iou50": f1_macro,
        "precision_micro_at_iou50": precision_micro,
        "recall_micro_at_iou50": recall_micro,
        "map50": float(ap_array[:, 0].mean()) if ap_array.size else 0.0,
        "map50_95": float(ap_array.mean()) if ap_array.size else 0.0,
        "detections": len(predictions),
        "ground_truth": int(micro_gt),
        "classes_with_gt": classes_with_gt,
    }


def draw_predictions(image: np.ndarray, boxes: np.ndarray, scores: np.ndarray,
                     classes: np.ndarray, config: SweepConfig) -> np.ndarray:
    output = image.copy()
    for box, score, cls in zip(boxes, scores, classes):
        color = ((37 * int(cls) + 67) % 255, (17 * int(cls) + 149) % 255, (29 * int(cls) + 211) % 255)
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        name = VISDRONE_NAMES[int(cls)] if int(cls) < len(VISDRONE_NAMES) else str(int(cls))
        cv2.putText(output, f"{name} {score:.2f}", (x1, max(12, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    title = (f"{config.name}: conf={config.conf:.2f}, small={config.small_conf:.2f}, "
             f"IoU={config.iou:.2f}, det={len(boxes)}")
    cv2.rectangle(output, (0, 0), (min(output.shape[1], 760), 25), (255, 255, 255), -1)
    cv2.putText(output, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50,
                (0, 0, 0), 1, cv2.LINE_AA)
    return output


def configs_from_args(args: argparse.Namespace) -> list[SweepConfig]:
    configs: list[SweepConfig] = []
    for iou in args.iou_values:
        for conf in args.conf_values:
            name = f"conf{int(round(conf * 100)):03d}_small{int(round(args.small_conf * 100)):03d}_iou{int(round(iou * 100)):03d}"
            configs.append(SweepConfig(
                name=name,
                conf=conf,
                small_conf=args.small_conf,
                small_area=args.small_area,
                iou=iou,
                max_det=args.max_det,
                num_classes=args.num_classes,
            ))
    return configs


def write_results(out_dir: Path, rows: list[dict], metadata: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "nms_sweep_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "nms_sweep_results.json").write_text(
        json.dumps({"metadata": metadata, "results": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def self_test() -> None:
    ground_truth = {
        "a": (np.asarray([[0, 0, 10, 10]], np.float32), np.asarray([0], np.int64)),
        "b": (np.asarray([[20, 20, 30, 30]], np.float32), np.asarray([0], np.int64)),
    }
    predictions = [
        Prediction("a", 0, 0.9, np.asarray([0, 0, 10, 10], np.float32)),
        Prediction("b", 0, 0.8, np.asarray([20, 20, 30, 30], np.float32)),
    ]
    metrics = evaluate(predictions, ground_truth, 1)
    assert metrics["precision_macro_at_iou50"] == 1.0
    assert metrics["recall_macro_at_iou50"] == 1.0
    assert metrics["map50"] > 0.99
    raw = np.zeros((1, 6, 5), dtype=np.float32)
    raw[0, 0] = [10, 30, 50, 70, 90]
    raw[0, 1] = [10, 30, 50, 70, 90]
    raw[0, 2] = 4
    raw[0, 3] = 4
    raw[0, 4] = [0.60, 0.50, 0.40, 0.01, 0.02]
    raw[0, 5] = [0.01, 0.02, 0.03, 0.99, 0.98]
    _, scores, classes = decode_and_nms(
        raw,
        NmsConfig(conf=0.05, small_conf=0.05, small_area=1.0,
                  iou=0.45, max_det=3, num_classes=2),
    )
    np.testing.assert_allclose(scores, [0.99, 0.98, 0.60], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(classes, [1, 1, 0])
    print("[self-test] evaluator passed")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if cv2 is None:
        raise SystemExit("OpenCV is required: install/import cv2 in the active environment")
    if args.onnx is None or args.images is None:
        raise SystemExit("--onnx and --images are required unless --self-test is used")
    if not args.onnx.is_file():
        raise FileNotFoundError(args.onnx)
    if not args.images.exists():
        raise FileNotFoundError(args.images)

    labels_dir = args.labels or infer_labels_dir(args.images)
    image_paths = list_images(args.images)
    if args.limit > 0:
        image_paths = image_paths[:args.limit]
    if not image_paths:
        raise RuntimeError(f"no images found under {args.images}")
    configs = configs_from_args(args)
    if len(configs) < 6:
        print(f"[warning] only {len(configs)} configurations; six or more are recommended")

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(args.onnx), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    if args.visual_images:
        visual_paths = {path.resolve() for path in args.visual_images}
    else:
        visual_paths = {path.resolve() for path in image_paths[:max(0, args.visual_count)]}
    visual_dir = args.out_dir / "visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)

    predictions: dict[str, list[Prediction]] = {config.name: [] for config in configs}
    ground_truth: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    inference_ms: list[float] = []
    start = time.perf_counter()

    for index, image_path in enumerate(image_paths, 1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"cannot read image: {image_path}")
        height, width = image.shape[:2]
        relative = image_path.relative_to(args.images) if args.images.is_dir() else Path(image_path.name)
        image_id = relative.as_posix()
        label_path = labels_dir / relative.with_suffix(".txt")
        ground_truth[image_id] = load_yolo_labels(label_path, width, height)

        padded, ratio, left, top = letterbox(image, args.imgsz)
        tensor = to_nchw(padded)
        before = time.perf_counter()
        raw = session.run([output_name], {input_name: tensor})[0]
        inference_ms.append((time.perf_counter() - before) * 1000.0)

        for config in configs:
            boxes, scores, classes = decode_and_nms(raw, config.nms_config())
            boxes = unscale_boxes(boxes, ratio, left, top, width, height)
            predictions[config.name].extend(
                Prediction(image_id, int(cls), float(score), box.copy())
                for box, score, cls in zip(boxes, scores, classes)
            )
            if image_path.resolve() in visual_paths:
                rendered = draw_predictions(image, boxes, scores, classes, config)
                safe_stem = image_id.replace("/", "__").rsplit(".", 1)[0]
                cv2.imwrite(str(visual_dir / f"{safe_stem}__{config.name}.jpg"), rendered)

        if index == 1 or index % 25 == 0 or index == len(image_paths):
            print(f"[infer] {index}/{len(image_paths)} images")

    rows: list[dict] = []
    for config in configs:
        metrics = evaluate(predictions[config.name], ground_truth, args.num_classes)
        row = {**asdict(config), **metrics}
        rows.append(row)

    rows.sort(key=lambda row: (row["f1_macro_at_iou50"], row["map50_95"]), reverse=True)
    for rank, row in enumerate(rows, 1):
        row["rank_by_f1"] = rank
        row["recommended"] = rank == 1
    # Keep stable, report-friendly column order after adding rank fields.
    rows = [{"rank_by_f1": row.pop("rank_by_f1"), "recommended": row.pop("recommended"), **row}
            for row in rows]

    metadata = {
        "model": str(args.onnx.resolve()),
        "images": str(args.images.resolve()),
        "labels": str(labels_dir.resolve()),
        "image_count": len(image_paths),
        "imgsz": args.imgsz,
        "threads": args.threads,
        "providers": session.get_providers(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "mean_inference_ms": float(np.mean(inference_ms)),
        "elapsed_seconds": time.perf_counter() - start,
        "precision_recall_definition": "macro at configured confidence gate and matching IoU=0.50",
        "ap_definition": "101-point interpolated AP; class mean over classes with ground truth",
    }
    write_results(args.out_dir, rows, metadata)

    print("\nrank  conf small_conf  iou       P       R      F1   mAP50  mAP50-95  detections")
    print("-" * 87)
    for row in rows:
        print(f"{row['rank_by_f1']:>4d}  {row['conf']:.2f}      {row['small_conf']:.2f}  "
              f"{row['iou']:.2f}  {row['precision_macro_at_iou50']:.4f}  "
              f"{row['recall_macro_at_iou50']:.4f}  {row['f1_macro_at_iou50']:.4f}  "
              f"{row['map50']:.4f}     {row['map50_95']:.4f}  {row['detections']:>10d}")
    winner = rows[0]
    print(f"\n[recommend] conf={winner['conf']:.2f}, small_conf={winner['small_conf']:.2f}, "
          f"small_area={winner['small_area']:.0f}, iou={winner['iou']:.2f}, "
          f"max_det={winner['max_det']} (highest macro F1; verify visual clutter before final adoption)")
    print(f"[results] {args.out_dir / 'nms_sweep_results.csv'}")
    print(f"[results] {args.out_dir / 'nms_sweep_results.json'}")
    print(f"[visuals] {visual_dir}")


if __name__ == "__main__":
    main()
