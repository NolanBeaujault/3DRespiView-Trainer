"""
Run an exported .tflite model on one image and draw the box it finds, to check a model before
copying it into the app.

    docker exec -it yolo-training python scripts/check_model.py \
        /data/5_exported_models/v4_obb/model_torse_v4_obb.tflite /data/3_yolo_dataset/v4_obb/images/val/IR_12.jpg

What it checks and shows:
    - the output has the shape the app reads, [1, 300, 7] (see export_tflite in pipeline.py);
    - the input size; the app feeds the model 640 x 640 images, so a model for the app must be
      trained with --imgsz 640 (the default);
    - the most confident box, printed and drawn in red on the image, saved as <image>_check.png
      next to the model.

The image goes through the same steps as in the app (YoloDetector in the app; its exact Python
copy is replay.py in the Viewer): grey levels, fitted into the square input with black bands
(letterbox), values scaled to 0-1. Each of the 300 rows of the output is
x, y, w, h, confidence, class, angle, with x, y, w, h as fractions of the square input.
"""

import argparse
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

APP_INPUT_SIZE = 640


def letterbox(grey, size):
    """
    Fit a grey image into a size x size square without distorting it: scale it, centre it, black bands.

    Returns:
        (tensor, ratio, pad_left, pad_top): tensor is (1, size, size, 3) float32 in 0-1; the other
        values map a point of the square back to the image: x_image = (x_square - pad_left) / ratio.
    """
    height, width = grey.shape
    ratio = min(size / width, size / height)
    new_w, new_h = round(width * ratio), round(height * ratio)
    resized = np.asarray(Image.fromarray(grey).resize((new_w, new_h), Image.BILINEAR))
    canvas = np.zeros((size, size), dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    tensor = np.repeat(canvas[:, :, np.newaxis], 3, axis=2).astype(np.float32) / 255.0
    return tensor[np.newaxis], ratio, (size - width * ratio) / 2, (size - height * ratio) / 2


def box_corners(cx, cy, w, h, angle):
    """Four corners of a box given by its centre, size and angle (radians), in pixels."""
    cos, sin = math.cos(angle), math.sin(angle)
    return [(cx + dx * cos - dy * sin, cy + dx * sin + dy * cos)
            for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a .tflite model on one image and draw the best box.")
    parser.add_argument("model", help="path of the .tflite file")
    parser.add_argument("image", help="path of an IR image (JPEG or PNG)")
    args = parser.parse_args(argv)

    from ai_edge_litert.interpreter import Interpreter  # installed in the training image

    # 1. Load the model and check it has the input and output the app expects.
    interpreter = Interpreter(model_path=args.model)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    size = int(input_info["shape"][1])
    if list(output_info["shape"]) != [1, 300, 7]:
        sys.exit(f"[-] Output shape {list(output_info['shape'])}, the app expects [1, 300, 7]. "
                 "Was the model exported with pipeline.py --tflite?")
    if size != APP_INPUT_SIZE:
        print(f"[!] Input {size} x {size}: fine for a test, but the app needs {APP_INPUT_SIZE} (--imgsz {APP_INPUT_SIZE}).")

    # 2. Prepare the image as the app does, and run the model.
    image = Image.open(args.image).convert("L")
    tensor, ratio, pad_left, pad_top = letterbox(np.asarray(image), size)
    interpreter.set_tensor(input_info["index"], tensor)
    interpreter.invoke()
    detections = interpreter.get_tensor(output_info["index"])[0]

    # 3. Keep the most confident box, back from the square to the image's pixels.
    x, y, w, h, confidence, _, angle = detections[detections[:, 4].argmax()]
    cx, cy = (x * size - pad_left) / ratio, (y * size - pad_top) / ratio
    box_w, box_h = w * size / ratio, h * size / ratio
    print(f"[+] Best box: centre ({cx:.0f}, {cy:.0f}) px, size {box_w:.0f} x {box_h:.0f} px, "
          f"angle {math.degrees(angle):.1f} deg, confidence {confidence:.2f}")

    # 4. Draw it and save the picture next to the model.
    picture = image.convert("RGB")
    ImageDraw.Draw(picture).polygon(box_corners(cx, cy, box_w, box_h, angle), outline=(255, 0, 0), width=2)
    name = os.path.splitext(os.path.basename(args.image))[0] + "_check.png"
    output = os.path.join(os.path.dirname(os.path.abspath(args.model)), name)
    picture.save(output)
    print(f"[+] Image with the box: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
