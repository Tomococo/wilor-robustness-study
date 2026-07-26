#!/usr/bin/env python3
"""Summarize WiLoR detection outputs for an improved benchmark split."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-root", type=Path, required=True)
    parser.add_argument(
        "--run-name",
        required=True,
        help="Directory label used for enhanced images and WiLoR results.",
    )
    parser.add_argument("--split", choices=("pilot", "test"), required=True)
    parser.add_argument(
        "--levels", nargs="+", default=["L1", "L2", "L3", "L4"]
    )
    return parser.parse_args()


def count_objs(directory: Path, image_id: str) -> int:
    return len(list(directory.glob(f"{image_id}_*.obj")))


def main() -> None:
    args = parse_args()
    input_root = (
        args.bench_root / "images_improved" / args.run_name / args.split
    )
    output_root = (
        args.bench_root / "results" / "improved" / args.run_name / args.split
    )
    clean_root = args.bench_root / "results" / "baseline" / "clean"
    rows: list[dict[str, object]] = []

    for level in args.levels:
        input_dir = input_root / level
        result_dir = output_root / level
        if not input_dir.is_dir():
            raise SystemExit(f"Enhanced images not found: {input_dir}")
        if not result_dir.is_dir():
            raise SystemExit(f"WiLoR results not found: {result_dir}")
        for image_path in sorted(input_dir.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image_id = image_path.stem
            detection_success = (result_dir / image_path.name).exists()
            hand_count = count_objs(result_dir, image_id)
            clean_count = count_objs(clean_root, image_id)
            if not detection_success:
                category = "missed"
            elif clean_count and hand_count > clean_count:
                category = "potential_false_positive"
            elif clean_count and hand_count < clean_count:
                category = "partial_miss"
            else:
                category = "pass"
            rows.append(
                {
                    "image_id": image_id,
                    "level": level,
                    "method": args.run_name,
                    "split": args.split,
                    "detection_success": int(detection_success),
                    "detected_hand_count": hand_count,
                    "clean_hand_count": clean_count,
                    "failure_category": category,
                }
            )

    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "summary_detection.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("level,total,detected,detection_rate,pass,missed,partial,false_positive")
    for level in args.levels:
        level_rows = [row for row in rows if row["level"] == level]
        counts = Counter(str(row["failure_category"]) for row in level_rows)
        detected = sum(int(row["detection_success"]) for row in level_rows)
        rate = detected / len(level_rows) if level_rows else 0.0
        print(
            f"{level},{len(level_rows)},{detected},{rate:.1%},"
            f"{counts['pass']},{counts['missed']},{counts['partial_miss']},"
            f"{counts['potential_false_positive']}"
        )
    print(f"\nSaved: {csv_path}")
    print("Note: potential_false_positive is a screening flag; inspect those images.")


if __name__ == "__main__":
    main()
