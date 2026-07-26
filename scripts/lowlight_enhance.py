#!/usr/bin/env python3
"""Adaptive low-light preprocessing for the WiLoR_RB40 benchmark."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_id_from_path(path: Path) -> str:
    """Return benchmark identity (for example H030) from H030_peace.jpg."""
    return path.stem.split("_", 1)[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enhance low-light images while preserving the benchmark split."
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--splits-csv", type=Path, required=True)
    parser.add_argument("--split", choices=("pilot", "test"), required=True)
    parser.add_argument("--method", choices=("gamma", "gamma_clahe"), required=True)
    parser.add_argument(
        "--run-name",
        default=None,
        help="Output directory label. Defaults to the method name.",
    )
    parser.add_argument(
        "--levels", nargs="+", default=["L1", "L2", "L3", "L4"]
    )
    parser.add_argument("--dark-threshold", type=float, default=0.10)
    parser.add_argument("--denoise-threshold", type=float, default=0.15)
    parser.add_argument("--target-luminance", type=float, default=0.38)
    parser.add_argument("--gamma-min", type=float, default=0.35)
    parser.add_argument("--gamma-max", type=float, default=0.90)
    parser.add_argument("--clahe-clip", type=float, default=1.5)
    parser.add_argument("--clahe-grid", type=int, default=8)
    parser.add_argument("--clahe-weight", type=float, default=0.30)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.input_root.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_root}")
    if not args.splits_csv.is_file():
        raise SystemExit(f"Split file not found: {args.splits_csv}")
    if not 0.0 < args.dark_threshold < 1.0:
        raise SystemExit("--dark-threshold must be between 0 and 1")
    if not 0.0 < args.target_luminance < 1.0:
        raise SystemExit("--target-luminance must be between 0 and 1")
    if not 0.0 <= args.clahe_weight <= 1.0:
        raise SystemExit("--clahe-weight must be between 0 and 1")
    if args.gamma_min <= 0 or args.gamma_min > args.gamma_max:
        raise SystemExit("Invalid gamma range")
    if not 1 <= args.jpeg_quality <= 100:
        raise SystemExit("--jpeg-quality must be between 1 and 100")


def load_split_rows(path: Path, split: str) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_id", "gesture_class", "split"}
    if not rows or not required.issubset(rows[0]):
        raise SystemExit(
            f"{path} must contain columns: {', '.join(sorted(required))}"
        )
    selected = {
        row["image_id"].strip(): row
        for row in rows
        if row["split"].strip().lower() == split
    }
    if not selected:
        raise SystemExit(f"No rows for split '{split}' in {path}")
    return selected


def normalized_luminance(image: np.ndarray) -> float:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    return float(lab[:, :, 0].mean() / 255.0)


def adaptive_gamma(mean_luminance: float, target: float, low: float, high: float) -> float:
    safe_mean = min(max(mean_luminance, 1e-3), 0.999)
    gamma = math.log(target) / math.log(safe_mean)
    return float(np.clip(gamma, low, high))


def enhance_image(
    image: np.ndarray,
    method: str,
    dark_threshold: float,
    denoise_threshold: float,
    target_luminance: float,
    gamma_min: float,
    gamma_max: float,
    clahe_clip: float,
    clahe_grid: int,
    clahe_weight: float,
) -> tuple[np.ndarray, dict[str, object]]:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    before = float(l_channel.mean() / 255.0)

    if before >= dark_threshold:
        return image, {
            "mean_luminance_before": before,
            "mean_luminance_after": before,
            "enhanced": False,
            "denoised": False,
            "gamma": 1.0,
        }

    denoised = before < denoise_threshold
    work_l = l_channel
    if denoised:
        work_l = cv2.fastNlMeansDenoising(
            work_l, None, h=3, templateWindowSize=7, searchWindowSize=21
        )

    gamma = adaptive_gamma(before, target_luminance, gamma_min, gamma_max)
    lut = np.array(
        [((value / 255.0) ** gamma) * 255.0 for value in range(256)],
        dtype=np.uint8,
    )
    gamma_l = cv2.LUT(work_l, lut)
    final_l = gamma_l

    if method == "gamma_clahe":
        clahe = cv2.createCLAHE(
            clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid)
        )
        clahe_l = clahe.apply(gamma_l)
        final_l = cv2.addWeighted(
            gamma_l, 1.0 - clahe_weight, clahe_l, clahe_weight, 0
        )

    output = cv2.cvtColor(
        cv2.merge((final_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR
    )
    after = normalized_luminance(output)
    return output, {
        "mean_luminance_before": before,
        "mean_luminance_after": after,
        "enhanced": True,
        "denoised": denoised,
        "gamma": gamma,
    }


def write_image(path: Path, image: np.ndarray, quality: int) -> None:
    suffix = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix in {".jpg", ".jpeg"} else []
    if not cv2.imwrite(str(path), image, params):
        raise RuntimeError(f"Failed to write image: {path}")


def main() -> None:
    args = parse_args()
    validate_args(args)
    run_name = args.run_name or args.method
    if not run_name.replace("_", "").replace("-", "").isalnum():
        raise SystemExit("--run-name may contain only letters, numbers, '_' and '-'")
    selected = load_split_rows(args.splits_csv, args.split)
    run_root = args.output_root / run_name / args.split
    run_root.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict[str, object]] = []

    for level in args.levels:
        source_dir = args.input_root / level
        if not source_dir.is_dir():
            raise SystemExit(f"Level directory not found: {source_dir}")
        destination_dir = run_root / level
        destination_dir.mkdir(parents=True, exist_ok=True)

        source_files = sorted(
            path
            for path in source_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_SUFFIXES
            and image_id_from_path(path) in selected
        )
        if len(source_files) != len(selected):
            missing = sorted(
                set(selected) - {image_id_from_path(path) for path in source_files}
            )
            raise SystemExit(
                f"{level}: expected {len(selected)} split images, found "
                f"{len(source_files)}. Missing: {', '.join(missing)}"
            )

        for source_path in source_files:
            image_id = image_id_from_path(source_path)
            output_path = destination_dir / source_path.name
            image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not read image: {source_path}")
            output, metrics = enhance_image(
                image=image,
                method=args.method,
                dark_threshold=args.dark_threshold,
                denoise_threshold=args.denoise_threshold,
                target_luminance=args.target_luminance,
                gamma_min=args.gamma_min,
                gamma_max=args.gamma_max,
                clahe_clip=args.clahe_clip,
                clahe_grid=args.clahe_grid,
                clahe_weight=args.clahe_weight,
            )
            if metrics["enhanced"]:
                write_image(output_path, output, args.jpeg_quality)
            else:
                shutil.copy2(source_path, output_path)
            row = {
                "image_id": image_id,
                "gesture_class": selected[image_id]["gesture_class"],
                "split": args.split,
                "level": level,
                "method": args.method,
                "run_name": run_name,
                "input_path": str(source_path),
                "output_path": str(output_path),
                **metrics,
                "dark_threshold": args.dark_threshold,
                "denoise_threshold": args.denoise_threshold,
                "target_luminance": args.target_luminance,
                "gamma_min": args.gamma_min,
                "gamma_max": args.gamma_max,
                "clahe_clip": args.clahe_clip,
                "clahe_grid": args.clahe_grid,
                "clahe_weight": args.clahe_weight,
            }
            log_rows.append(row)
            print(
                f"[{run_name}/{args.split}/{level}] {source_path.name}: "
                f"{metrics['mean_luminance_before']:.3f} -> "
                f"{metrics['mean_luminance_after']:.3f}, "
                f"gamma={metrics['gamma']:.3f}"
            )

    log_path = run_root / "enhancement_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\nDone: {len(log_rows)} images")
    print(f"Images: {run_root}")
    print(f"Log:    {log_path}")


if __name__ == "__main__":
    main()
