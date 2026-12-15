# Train a new model for the app

From real IR frames to a `.tflite` in the phone. Do the
[tutorial](../tutorials/01_train_on_synthetic_data.md) first: the steps below are the same, with real
data and the default settings.

Real frames are patient data: they stay in `../3DRespiView-Results/training/`, never in this
repository.

## 1. Collect IR frames

**Not automated yet.** The frames of the first models (`IR4OBB_<date>_<time>.jpg`, one every
2 seconds, 800 x 1280 portrait) were captured with an earlier version of the app, which no longer has
that mode. There is no tool yet to take frames out of recorded sessions.

Until there is one, the frames must look like what the model sees in the app: the IR image of a
session (`ir/IR_*.raw`), turned to portrait and normalised as the app does. The Viewer shows exactly
that view (`python3 scripts/frame_view.py <session> --ir --frame <n>` in the Viewer folder).

Put the frames, as JPEG, in `../3DRespiView-Results/training/1_raw_data/`.

## 2. Annotate in Label Studio

1. Open http://localhost:8080 and create a project (or open the existing one).
2. Connect the frames: *Settings → Cloud Storage → Add Source Storage → Local files*, path
   `/label-studio/images` (that is `1_raw_data/` seen from the Label Studio container), then *Sync*.
3. Labeling interface: one label, `thoracoabdominal`, drawn as a rectangle that can be rotated
   (*RectangleLabels* with rotation) or as 4 points (*PolygonLabels*).
4. On each frame, outline the thoraco-abdominal region (chest and belly together).

Stop Label Studio (`docker compose stop label-studio`) before copying `3DRespiView-Results` to
another machine: its database must not change during the copy.

## 3. Export a new dataset version

In Label Studio: *Export → YOLO*. Extract the archive into a **new** folder, flat:

```
../3DRespiView-Results/training/3_yolo_dataset/v4_obb/images/*.jpg
../3DRespiView-Results/training/3_yolo_dataset/v4_obb/labels/*.txt
```

Name it after the last version (`v3_obb` exists, so `v4_obb`). Never add images to a version that has
already been trained: make a new version (why: [Design choices](../explanation/design_choices.md#the-split-is-never-redone)).

## 4. Train and export

```bash
docker exec -it yolo-training python scripts/pipeline.py v4_obb --tflite
```

Keep the defaults (100 epochs, 640 pixels: the size the app uses). On a laptop without GPU, count
hours rather than minutes. Every option: `python scripts/pipeline.py --help`.

Look at `4_training_results/v4_obb/results.png`: the validation losses should go down and level off.
If they go back up while the training losses keep going down, the model is learning the training
images by heart; fewer epochs or more images will help.

## 5. Check the model

Run it on a few validation images, preferably difficult ones (blanket, arm across the chest):

```bash
docker exec -it yolo-training python scripts/check_model.py \
    /data/5_exported_models/v4_obb/model_torse_v4_obb.tflite /data/3_yolo_dataset/v4_obb/images/val/<image>.jpg
```

It must not print a warning about the input size, and the red box in `<image>_check.png` must
cover the thoraco-abdominal region.

## 6. Put it in the app

Copy `5_exported_models/v4_obb/model_torse_v4_obb.tflite` into the app's model folder, as described
in the app's repository. From then on, every analysis the phone records carries the model's SHA-256
in `analysis.json`: compare it with the `sha256` of `model_card.json` to know which dataset and
training run produced a result. The Viewer lists the exported models with their card
(`docker compose exec backend python -m app.cli models`, in the Viewer folder).

To compare the new model with the old one on sessions already recorded, without the phone, use
*Analyser avec un autre modèle YOLO* in the Viewer dashboard.
