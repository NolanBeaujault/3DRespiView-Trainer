# Tutorial: train a model on synthetic data

You will make a small dataset of fake IR frames, train a model on it, export it for the app, and check
that it finds the box. It takes about 10 minutes on a laptop without GPU, and needs no patient image.

The model you get is useless in the app: the goal is to see every step of the real pipeline work on
your machine, and to know what each step produces.

**Before you start:** the [Install](../../README.md#install) of the README is done, and
`docker ps` lists a container named `yolo-training`. All commands are run from the
`3DRespiView-Trainer` folder.

## 1. Make the dataset

```bash
docker exec -it yolo-training python scripts/make_synthetic_dataset.py synthetic_demo
```

You should see:

```
[+] 60 synthetic images and labels in /data/3_yolo_dataset/synthetic_demo
```

`/data` is the inside-the-container name of `../3DRespiView-Results/training/`. Open
`../3DRespiView-Results/training/3_yolo_dataset/synthetic_demo/`: there are 60 images in `images/`
and 60 text files in `labels/`, one per image. Here are four of them, with their label drawn in blue:

![Four synthetic frames with their labels](../images/synthetic_frames.png)

Open one label, for example `labels/synth_000.txt`:

```
0 0.004814 0.502051 0.555897 0.417637 0.713557 0.819696 0.162474 0.904109
```

`0` is the class (`thoracoabdominal`, the only one), then come the four corners of the box, x and y,
as a share of the image width and height. This is exactly what Label Studio writes when you export
real annotations: from here on, the pipeline cannot tell the difference.

## 2. Train and export

```bash
docker exec -it yolo-training python scripts/pipeline.py synthetic_demo --epochs 2 --imgsz 320 --tflite
```

2 epochs and 320-pixel images keep it short (a real model uses the defaults: 100 epochs, 640 pixels).
The command goes through the three steps of `pipeline.py`:

1. **Split**: `[+] Split (seed 42): 48 train / 12 val, recorded in split.json`. 20 % of the images
   are set aside to measure the model on images it never trained on.
2. **Train**: Ultralytics prints one block per epoch. The last lines measure the model on the 12
   validation images; you should get numbers close to these (they can differ slightly on another
   processor):
   ```
                    Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                      all         12         12          1      0.905      0.975      0.871
   ```
   mAP50 is the share of boxes found with at least 50 % overlap with the label: 0.975 is high
   because the task is easy (a bright rectangle on a dark background).
3. **Export**: about a minute, then
   ```
   [+] Model for the app: /data/5_exported_models/synthetic_demo/model_torse_synthetic_demo.tflite
       sha256 fc22a485... (written in model_card.json; the app records it in analysis.json)
   ```
   Your hash will differ: it depends on the exact weights, which vary slightly between processors.

## 3. Look at what was produced

```
../3DRespiView-Results/training/
├── 3_yolo_dataset/synthetic_demo/
│   ├── images/train/, images/val/        the images, now split
│   ├── labels/train/, labels/val/
│   ├── split.json                        which image went where, and the seed
│   └── dataset.yaml                      written for Ultralytics
├── 4_training_results/synthetic_demo/
│   ├── results.png                       loss and metrics, epoch by epoch
│   └── weights/best.pt                   the trained model (PyTorch)
└── 5_exported_models/synthetic_demo/
    ├── model_torse_synthetic_demo.tflite the model for the app
    └── model_card.json                   how this model was made
```

Open `model_card.json`. It records the dataset version and its split, the training settings, the
metrics above, the Ultralytics version (8.4.82), and the SHA-256 of the `.tflite`. Every analysis the
app records carries that same SHA-256: this is how a result in the dashboard is traced back to the
model, and the model to its images.

## 4. Check the model on an image

```bash
docker exec -it yolo-training python scripts/check_model.py \
    /data/5_exported_models/synthetic_demo/model_torse_synthetic_demo.tflite \
    /data/3_yolo_dataset/synthetic_demo/images/val/synth_009.jpg
```

```
[!] Input 320 x 320: fine for a test, but the app needs 640 (--imgsz 640).
[+] Best box: centre (75, 79) px, size 96 x 165 px, angle -14.3 deg, confidence 0.68
[+] Image with the box: /data/5_exported_models/synthetic_demo/synth_009_check.png
```

The script prepares the image the way the app does and checks that the model's output has the shape
the app reads. The warning is expected: you trained at 320 pixels to go fast. Open
`synth_009_check.png`:

![The box found by the model on a validation image](../images/synth_009_check.png)

The red box sits on the rectangle: the whole chain works.

## 5. Clean up

```bash
rm -r ../3DRespiView-Results/training/3_yolo_dataset/synthetic_demo \
      ../3DRespiView-Results/training/4_training_results/synthetic_demo \
      ../3DRespiView-Results/training/5_exported_models/synthetic_demo
```

## Next

- [Train a new model for the app](../how-to/train_a_model_for_the_app.md): the same steps, with real
  IR frames annotated in Label Studio.
- [Design choices](../explanation/design_choices.md): why the split is never redone, why the versions
  are fixed.
