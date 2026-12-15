"""
Train the YOLO OBB model that finds the thoraco-abdominal region in the app's IR frames.

Steps:
    1. split the dataset into train/ and val/ (once: later runs reuse the same split),
    2. train YOLO26n-OBB with Ultralytics,
    3. with --tflite, export the model for the Android app and write its model card.

Runs inside the training container, where ../3DRespiView-Results/training is mounted at /data:

    docker exec -it yolo-training python scripts/pipeline.py v4_obb
    docker exec -it yolo-training python scripts/pipeline.py v4_obb --tflite
    docker exec -it yolo-training python scripts/pipeline.py --help

Data, one folder per dataset version (here v4_obb):

    reads   /data/3_yolo_dataset/v4_obb/images/*.jpg      IR frames, Label Studio "YOLO" export
            /data/3_yolo_dataset/v4_obb/labels/*.txt      one box per line: class x1 y1 ... x4 y4,
                                                          corners normalised to 0-1
            /data/weights/yolo26n-obb.pt                  base weights (downloaded if absent)
    writes  /data/3_yolo_dataset/v4_obb/split.json        which image went to train / val
            /data/4_training_results/v4_obb/              Ultralytics run: curves, weights/best.pt
            /data/5_exported_models/v4_obb/model_torse_v4_obb.tflite + model_card.json

The model card records the SHA-256 of the .tflite. The app writes the same hash in every
analysis.json, so any result in the dashboard can be traced back to its dataset and training run.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from datetime import datetime

DATA = os.environ.get("TRAINING_DATA_DIR", "/data")
CLASS_NAMES = {0: "thoracoabdominal"}
BASE_MODEL = "yolo26n-obb.pt"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def sha256_of(path):
    """SHA-256 of a file, read by 1 MB chunks so a large model never has to fit in memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_for(image_name):
    """Name of the label file of an image: IR_12.jpg -> IR_12.txt."""
    return os.path.splitext(image_name)[0] + ".txt"


def split_dataset(dataset_dir, seed, val_ratio):
    """
    Move the images and their labels into train/ and val/ subfolders, once.

    Returns:
        (train, val): the image file names of each part, sorted.
    """
    # A split is never redone: after a reshuffle, images the model has already trained on would
    # land in val/, and the validation metrics in model_card.json would look better than the model
    # is (data leakage). Keeping one split per dataset version also lets each model be traced back
    # to the exact images it was trained and validated on.

    images_dir = os.path.join(dataset_dir, "images")
    labels_dir = os.path.join(dataset_dir, "labels")

    # 1. Look at what is there: images not split yet, and an earlier split, if any.
    unsplit = sorted(f for f in os.listdir(images_dir)
                     if f.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(os.path.join(images_dir, f)))
    earlier = {part: sorted(os.listdir(os.path.join(images_dir, part)))
               for part in ("train", "val") if os.path.isdir(os.path.join(images_dir, part))}

    # 2. Reuse the earlier split, or stop if the folder is in a state we cannot interpret.
    if earlier.get("train") and not unsplit:
        print(f"[+] Split already done, reused: {len(earlier['train'])} train / {len(earlier.get('val', []))} val")
        return earlier["train"], earlier.get("val", [])
    if earlier.get("train") and unsplit:
        sys.exit(f"[-] {images_dir} holds both split folders and {len(unsplit)} unsplit images. "
                 "Put the new images in a new dataset version instead.")
    if not unsplit:
        sys.exit(f"[-] No image found in {images_dir}. Extract the Label Studio YOLO export there "
                 "(images/ and labels/ side by side, no subfolder).")

    # An image without a label is a valid "nothing to find here" example for YOLO.
    missing = [f for f in unsplit if not os.path.isfile(os.path.join(labels_dir, label_for(f)))]
    if missing:
        print(f"[!] {len(missing)} image(s) without label (kept as background), e.g. {missing[0]}")

    # 3. Shuffle with the seed and cut. At least one validation image, unless there is only one image.
    shuffled = unsplit[:]
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_ratio)) if len(shuffled) > 1 else 0
    val, train = sorted(shuffled[:n_val]), sorted(shuffled[n_val:])

    # 4. Move each image and its label into its part.
    for part, names in (("train", train), ("val", val)):
        os.makedirs(os.path.join(images_dir, part), exist_ok=True)
        os.makedirs(os.path.join(labels_dir, part), exist_ok=True)
        for name in names:
            shutil.move(os.path.join(images_dir, name), os.path.join(images_dir, part, name))
            label = os.path.join(labels_dir, label_for(name))
            if os.path.exists(label):
                shutil.move(label, os.path.join(labels_dir, part, label_for(name)))

    # 5. Record the split next to the dataset.
    with open(os.path.join(dataset_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "valRatio": val_ratio, "createdAt": datetime.now().isoformat(timespec="seconds"),
                   "train": train, "val": val}, f, indent=2)
    print(f"[+] Split (seed {seed}): {len(train)} train / {len(val)} val, recorded in split.json")
    return train, val


def write_dataset_yaml(dataset_dir):
    """Write dataset.yaml, the file that tells Ultralytics where the images are and the class names."""
    path = os.path.join(dataset_dir, "dataset.yaml")
    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"path: {dataset_dir}\ntrain: images/train\nval: images/val\n\nnames:\n{names}\n")
    return path


def base_model_path():
    """The base weights in /data/weights/ if they are there; otherwise the bare name, which Ultralytics downloads."""
    local = os.path.join(DATA, "weights", BASE_MODEL)
    return local if os.path.isfile(local) else BASE_MODEL


def metrics_of(trainer):
    """Final metrics of the run (mAP, precision...), rounded. Empty if Ultralytics does not give them."""
    try:
        return {k: round(float(v), 4) for k, v in trainer.metrics.items()}
    except Exception:  # noqa: BLE001 - the metrics only inform the model card, they must not stop the export
        return {}


def export_tflite(best_pt, imgsz, version):
    """
    Convert best.pt to TFLite and copy it to /data/5_exported_models/<version>/model_torse_<version>.tflite.

    Returns:
        the path of the copied .tflite.
    """
    from ultralytics import YOLO

    # end2end=True: the model outputs its 300 best boxes, already sorted, shape [1, 300, 7]
    # (x, y, w, h, confidence, class, angle). This is what the app reads. Without it, the output
    # is the raw [1, 6, N] predictions, which the app cannot read. Written out so that it never
    # depends on an Ultralytics default.
    exported = str(YOLO(best_pt).export(format="tflite", imgsz=imgsz, end2end=True) or "")
    # Older Ultralytics versions return nothing: look where they write the file.
    if not os.path.isfile(exported):
        candidate = os.path.join(os.path.dirname(best_pt), "best_saved_model", "best_float32.tflite")
        exported = candidate if os.path.isfile(candidate) else ""
    if not exported:
        sys.exit("[-] The TFLite file could not be found after the export.")

    export_dir = os.path.join(DATA, "5_exported_models", version)
    os.makedirs(export_dir, exist_ok=True)
    target = os.path.join(export_dir, f"model_torse_{version}.tflite")
    shutil.copy2(exported, target)
    return target


def write_model_card(tflite_path, args, train, val, base, run_dir, best_pt, trainer):
    """Write model_card.json next to the .tflite: everything needed to know how this model was made."""
    import ultralytics

    card = {
        "name": os.path.basename(tflite_path),
        "sha256": sha256_of(tflite_path),
        "createdAt": datetime.now().isoformat(timespec="seconds"),
        "dataset": {"version": args.version, "train": len(train), "val": len(val),
                    "seed": args.seed, "valRatio": args.val_ratio},
        "training": {"baseModel": os.path.basename(base), "epochs": args.epochs, "imgsz": args.imgsz,
                     "runDir": os.path.relpath(run_dir, DATA), "bestPtSha256": sha256_of(best_pt),
                     "ultralytics": ultralytics.__version__, "metrics": metrics_of(trainer)},
        "classes": CLASS_NAMES,
    }
    with open(os.path.join(os.path.dirname(tflite_path), "model_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, indent=2)
    return card


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Split, train and optionally export a YOLO OBB model.",
        epilog="example: python scripts/pipeline.py v4_obb --tflite")
    parser.add_argument("version", help="dataset version, e.g. v4_obb (folder in 3_yolo_dataset/)")
    parser.add_argument("--tflite", action="store_true", help="export model_torse_<version>.tflite for the app")
    parser.add_argument("--epochs", type=int, default=100, help="training epochs (default: 100)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="training image size in pixels (default: 640, the size the app uses)")
    parser.add_argument("--seed", type=int, default=42, help="seed of the train/val split and of the training")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="share of images kept for validation")
    args = parser.parse_args(argv)

    # Imported here, not at the top: --help works without Ultralytics, and the tests replace it.
    from ultralytics import YOLO
    import ultralytics

    dataset_dir = os.path.join(DATA, "3_yolo_dataset", args.version)
    if not os.path.isdir(os.path.join(dataset_dir, "images")):
        sys.exit(f"[-] Dataset not found: {dataset_dir}/images")

    # 1. Split.
    train, val = split_dataset(dataset_dir, args.seed, args.val_ratio)
    yaml_path = write_dataset_yaml(dataset_dir)

    # 2. Train.
    print(f"--- YOLO OBB TRAINING: {args.version} ({args.epochs} epochs, ultralytics {ultralytics.__version__}) ---")
    base = base_model_path()
    model = YOLO(base)
    model.train(data=yaml_path, epochs=args.epochs, imgsz=args.imgsz, seed=args.seed,
                project=os.path.join(DATA, "4_training_results"), name=args.version)
    run_dir = str(model.trainer.save_dir)
    best_pt = os.path.join(run_dir, "weights", "best.pt")
    print(f"[+] Training done: {run_dir}")

    if not args.tflite:
        print("[+] Mobile export skipped (add --tflite to build the model for the app).")
        return 0

    # 3. Export for the app, with its model card.
    print("--- TFLITE EXPORT ---")
    tflite_path = export_tflite(best_pt, args.imgsz, args.version)
    card = write_model_card(tflite_path, args, train, val, base, run_dir, best_pt, model.trainer)
    print(f"[+] Model for the app: {tflite_path}")
    print(f"    sha256 {card['sha256']} (written in model_card.json; the app records it in analysis.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
