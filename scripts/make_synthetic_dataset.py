"""
Make a small synthetic dataset, to try the training pipeline without any patient image.

Each image is a dark, noisy background with one bright, slightly tilted rectangle: the "torso".
Its label is the rectangle's four corners, in the same format as a Label Studio YOLO export, so
pipeline.py cannot tell the difference. A model trained on it is useless in the app: the goal is
only to check that the whole chain runs, on any machine.

    docker exec -it yolo-training python scripts/make_synthetic_dataset.py synthetic_demo
    docker exec -it yolo-training python scripts/pipeline.py synthetic_demo --epochs 2 --imgsz 320 --tflite

Writes, in /data/3_yolo_dataset/<version>/ (the folder must not exist yet):

    images/synth_000.jpg ...   200 x 320 pixels, portrait like the app's IR frames (800 x 1280), RGB
    labels/synth_000.txt ...   "0 x1 y1 x2 y2 x3 y3 x4 y4": class 0, corners normalised to 0-1

Needs numpy and Pillow (both in the training container).
"""

import argparse
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

DATA = os.environ.get("TRAINING_DATA_DIR", "/data")
WIDTH, HEIGHT = 200, 320  # same 5:8 portrait shape as the app's frames, 4 times smaller


def torso_corners(rng):
    """
    Corners of a random tilted rectangle that stays inside the image.

    Returns:
        four (x, y) points in pixels, clockwise from the top left.
    """
    # 1. Size and tilt, in ranges that look like a chest seen from above.
    half_w = rng.uniform(0.22, 0.32) * WIDTH
    half_h = rng.uniform(0.18, 0.28) * HEIGHT
    angle = math.radians(rng.uniform(-15, 15))
    cos, sin = math.cos(angle), math.sin(angle)

    # 2. Centre: the tilted rectangle reaches this far from it on each axis, so it never leaves the image.
    reach_x = half_w * abs(cos) + half_h * abs(sin)
    reach_y = half_w * abs(sin) + half_h * abs(cos)
    cx = rng.uniform(reach_x, WIDTH - reach_x)
    cy = rng.uniform(reach_y, HEIGHT - reach_y)

    # 3. Rotate the four corners of the upright rectangle around the centre.
    corners = []
    for dx, dy in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)):
        corners.append((cx + dx * cos - dy * sin, cy + dx * sin + dy * cos))
    return corners


def draw_frame(rng, corners):
    """A grey IR-like image: noisy background, brighter torso, blurred edges. Returns a PIL RGB image."""
    background = rng.normal(40, 12, size=(HEIGHT, WIDTH)).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(background, mode="L")
    ImageDraw.Draw(image).polygon(corners, fill=int(rng.uniform(140, 200)))
    image = image.filter(ImageFilter.GaussianBlur(radius=2))
    # Noise again on top, so the torso is not a perfectly flat patch.
    pixels = np.asarray(image, dtype=np.float64) + rng.normal(0, 8, size=(HEIGHT, WIDTH))
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8), mode="L").convert("RGB")


def make_dataset(dataset_dir, count, seed):
    """Write count images and their labels in dataset_dir/images and dataset_dir/labels."""
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(dataset_dir, "images"))
    os.makedirs(os.path.join(dataset_dir, "labels"))
    for i in range(count):
        corners = torso_corners(rng)
        draw_frame(rng, corners).save(os.path.join(dataset_dir, "images", f"synth_{i:03d}.jpg"), quality=95)
        coordinates = " ".join(f"{x / WIDTH:.6f} {y / HEIGHT:.6f}" for x, y in corners)
        with open(os.path.join(dataset_dir, "labels", f"synth_{i:03d}.txt"), "w", encoding="utf-8") as f:
            f.write(f"0 {coordinates}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Make a synthetic YOLO OBB dataset to try pipeline.py without patient images.",
        epilog="example: python scripts/make_synthetic_dataset.py synthetic_demo")
    parser.add_argument("version", help="name of the dataset folder to create in 3_yolo_dataset/")
    parser.add_argument("--count", type=int, default=60, help="number of images (default: 60)")
    parser.add_argument("--seed", type=int, default=0, help="same seed, same images (default: 0)")
    args = parser.parse_args(argv)

    dataset_dir = os.path.join(DATA, "3_yolo_dataset", args.version)
    if os.path.exists(dataset_dir):
        sys.exit(f"[-] {dataset_dir} already exists: choose another name or delete it.")
    make_dataset(dataset_dir, args.count, args.seed)
    print(f"[+] {args.count} synthetic images and labels in {dataset_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
