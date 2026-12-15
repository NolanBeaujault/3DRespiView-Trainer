# Files and formats

Everything the Trainer reads and writes. Inside the containers, `../3DRespiView-Results/training/`
is mounted at `/data` (training container) and its two first folders at `/label-studio/...`
(Label Studio).

## Folders

| Folder | Written by | Content |
|---|---|---|
| `1_raw_data/` | you | IR frames to annotate (JPEG), served to Label Studio |
| `2_label_studio/` | Label Studio | its database (`label_studio.sqlite3`) and uploads; copied between machines, never edited by hand |
| `3_yolo_dataset/<version>/` | you (Label Studio export), then `pipeline.py` | one dataset version: `images/`, `labels/`, then `split.json` and `dataset.yaml` |
| `4_training_results/<version>/` | Ultralytics | one training run: curves, `results.csv`, `weights/best.pt` |
| `5_exported_models/<version>/` | `pipeline.py --tflite` | `model_torse_<version>.tflite` and `model_card.json` |
| `weights/` | you, optional | base weights `yolo26n-obb.pt`; downloaded by Ultralytics if absent |

## Label file

One `.txt` per image, same name (`IR_12.jpg` → `IR_12.txt`), one line per box:

```
0 x1 y1 x2 y2 x3 y3 x4 y4
```

`0` is the class (`thoracoabdominal`), then the four corners, x as a share of the image width and y as
a share of its height (0 to 1). An image without a label file is kept as a background image (nothing
to find).

## `split.json`

Written once, when a dataset version is first trained.

| Key | Meaning |
|---|---|
| `seed` | seed of the shuffle (`--seed`) |
| `valRatio` | share of images kept for validation (`--val-ratio`) |
| `createdAt` | local time of the split |
| `train`, `val` | the image file names of each part |

## `model_card.json`

Written next to each exported model.

| Key | Meaning |
|---|---|
| `name` | file name of the `.tflite` |
| `sha256` | SHA-256 of the `.tflite`; the app writes the same value in each `analysis.json` |
| `createdAt` | time of the export (time zone of the container: UTC) |
| `dataset` | `version`, number of `train` and `val` images, `seed`, `valRatio` |
| `training` | `baseModel`, `epochs`, `imgsz`, `runDir` (relative to the training folder), `bestPtSha256`, `ultralytics` version, final validation `metrics` |
| `classes` | `{"0": "thoracoabdominal"}` |

## Model input and output

What the app expects from a `.tflite` (checked by `scripts/check_model.py`):

| | Shape | Content |
|---|---|---|
| Input | `[1, 640, 640, 3]` float32 | the IR frame in grey levels, fitted into the square with black bands (letterbox), copied into the 3 channels, values 0-1 |
| Output | `[1, 300, 7]` float32 | 300 boxes; per box `x, y, w, h, confidence, class, angle`: centre and size as a share of the 640-pixel square, angle in radians |

The output shape comes from `end2end=True` in `pipeline.py`'s export. The app's code that reads it is
`YoloDetector`; its exact Python copy is `backend/app/services/replay.py` in the Viewer.

## Scripts

Each script's options are in its `--help`, run inside the training container:

| Script | Does |
|---|---|
| `scripts/pipeline.py` | split, train, export |
| `scripts/check_model.py` | run a `.tflite` on one image, check its shapes, draw the box |
| `scripts/make_synthetic_dataset.py` | make a fake dataset for the tutorial and the tests |
