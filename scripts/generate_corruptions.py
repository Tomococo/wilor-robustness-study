#!/usr/bin/env python3
"""Regenerate WiLoR-RB40 corruptions from images/clean."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import convolve

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "config/benchmark_config.json").read_text())

def low_light(image, p, seed):
    a = np.asarray(image, dtype=np.float32) / 255
    a = np.power(np.clip(a * p["brightness"], 0, 1), p["gamma"])
    a += np.random.default_rng(seed).normal(0, p["noise_sigma"] / 255, a.shape)
    return Image.fromarray(np.uint8(np.round(np.clip(a, 0, 1) * 255)), "RGB")

def kernel(n, angle=0):
    k = np.zeros((n, n), np.float32); c = (n - 1) / 2; t = math.radians(angle)
    for q in np.linspace(-c, c, n * 4):
        x, y = round(c + q * math.cos(t)), round(c + q * math.sin(t))
        if 0 <= x < n and 0 <= y < n: k[y, x] = 1
    return k / k.sum()

def blur(image, p):
    a = np.asarray(image, dtype=np.float32); k = kernel(p["kernel"], p["angle"])
    b = np.stack([convolve(a[:, :, c], k, mode="reflect") for c in range(3)], 2)
    return Image.fromarray(np.uint8(np.clip(np.round(b), 0, 255)), "RGB")

def occ(image, ratio):
    out = image.copy(); d = ImageDraw.Draw(out); s = math.sqrt(ratio)
    w, h = int(out.width * s), int(out.height * s)
    x, y = (out.width - w) // 2, (out.height - h) // 2
    d.rectangle((x, y, x + w, y + h), fill=(96, 96, 96)); return out

for i, src in enumerate(sorted((ROOT / "images/clean").glob("*.jpg"))):
    im = Image.open(src).convert("RGB")
    for level, p in CFG["low_light"].items():
        out = ROOT / "images/low_light" / level / src.name; out.parent.mkdir(parents=True, exist_ok=True)
        low_light(im, p, CFG["seed"] + i * 10 + int(level[1])).save(out, quality=CFG["jpeg_quality"], optimize=True)
    for level, p in CFG["motion_blur"].items():
        out = ROOT / "images/motion_blur" / level / src.name; out.parent.mkdir(parents=True, exist_ok=True)
        blur(im, p).save(out, quality=CFG["jpeg_quality"], optimize=True)
    for level, p in CFG["occlusion_supplemental"].items():
        out = ROOT / "images/occlusion_supplemental" / level / src.name; out.parent.mkdir(parents=True, exist_ok=True)
        occ(im, p["area_ratio"]).save(out, quality=CFG["jpeg_quality"], optimize=True)
print("Regeneration complete.")
