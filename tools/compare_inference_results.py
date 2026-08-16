"""Compare detection and mask outputs produced by test_trt_rtx.exe."""

from __future__ import annotations

import argparse
import csv
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Detection:
    index: int
    label: int
    score: float
    box: tuple[float, float, float, float]


def read_detections(path: Path, threshold: float) -> list[Detection]:
    with path.open(newline="") as file:
        rows = csv.DictReader(file)
        return [
            Detection(
                int(row["index"]), int(row["label"]), float(row["score"]),
                (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
            )
            for row in rows
            if float(row["score"]) >= threshold
        ]


def iou(a: Detection, b: Detection) -> float:
    x1, y1 = max(a.box[0], b.box[0]), max(a.box[1], b.box[1])
    x2, y2 = min(a.box[2], b.box[2]), min(a.box[3], b.box[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a.box[2] - a.box[0]) * max(0.0, a.box[3] - a.box[1])
    area_b = max(0.0, b.box[2] - b.box[0]) * max(0.0, b.box[3] - b.box[1])
    return intersection / (area_a + area_b - intersection) if intersection else 0.0


def match(reference: list[Detection], candidate: list[Detection], min_iou: float) -> list[tuple[Detection, Detection, float]]:
    used: set[int] = set()
    pairs: list[tuple[Detection, Detection, float]] = []
    for ref in sorted(reference, key=lambda item: item.score, reverse=True):
        choices = [
            (iou(ref, test), test)
            for test in candidate
            if test.index not in used and test.label == ref.label
        ]
        if not choices:
            continue
        overlap, test = max(choices, key=lambda item: item[0])
        if overlap < min_iou:
            continue
        used.add(test.index)
        pairs.append((ref, test, overlap))
    return pairs


def read_masks(path: Path) -> np.ndarray:
    with path.open("rb") as file:
        rank = struct.unpack("<Q", file.read(8))[0]
        shape = struct.unpack("<" + "q" * rank, file.read(8 * rank))
        count = struct.unpack("<Q", file.read(8))[0]
        values = np.fromfile(file, dtype="<f4", count=count)
    if values.size != count or int(np.prod(shape)) != count:
        raise ValueError(f"invalid mask dump: {path}")
    return values.reshape(shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference-masks", type=Path, required=True)
    parser.add_argument("--candidate-masks", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--min-match-iou", type=float, default=0.5)
    args = parser.parse_args()

    reference = read_detections(args.reference, args.threshold)
    candidate = read_detections(args.candidate, args.threshold)
    pairs = match(reference, candidate, args.min_match_iou)
    reference_masks = read_masks(args.reference_masks)[0]
    candidate_masks = read_masks(args.candidate_masks)[0]
    if not pairs:
        raise RuntimeError("no matched detections")

    box_ious = np.array([overlap for _, _, overlap in pairs])
    score_diffs = np.array([abs(ref.score - test.score) for ref, test, _ in pairs])
    mask_ious = []
    mask_maes = []
    for ref, test, _ in pairs:
        ref_logits = reference_masks[ref.index]
        test_logits = candidate_masks[test.index]
        ref_binary = ref_logits > 0.0
        test_binary = test_logits > 0.0
        union = np.logical_or(ref_binary, test_binary).sum()
        mask_ious.append(np.logical_and(ref_binary, test_binary).sum() / union if union else 1.0)
        mask_maes.append(np.abs(ref_logits - test_logits).mean())

    print(f"threshold={args.threshold:.2f}")
    print(f"detections reference/candidate={len(reference)}/{len(candidate)}")
    print(f"min_match_iou={args.min_match_iou:.2f}")
    print(f"matched/unmatched_reference/unmatched_candidate={len(pairs)}/{len(reference)-len(pairs)}/{len(candidate)-len(pairs)}")
    print(f"box_iou min/mean={box_ious.min():.6f}/{box_ious.mean():.6f}")
    print(f"score_abs_diff max/mean={score_diffs.max():.6f}/{score_diffs.mean():.6f}")
    print(f"mask_iou min/mean={min(mask_ious):.6f}/{np.mean(mask_ious):.6f}")
    print(f"mask_logit_mae max/mean={max(mask_maes):.6f}/{np.mean(mask_maes):.6f}")


if __name__ == "__main__":
    main()
