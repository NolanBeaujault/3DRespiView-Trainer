# Design choices

Why the Trainer works the way it does. Read this before changing one of these choices.

## Oriented boxes

An infant lies in any direction in the bed. An upright box around a tilted torso also takes in the
mattress, the arms or the blanket, and the depth of those pixels would enter the breathing volume. An
oriented box (OBB, *oriented bounding box*) turns with the torso and keeps the region tight.
YOLO26n-OBB is the smallest Ultralytics model that predicts such boxes: it runs on the phone for every
session.

## The split is never redone

`pipeline.py` splits a dataset version into train and validation images once, and later runs reuse
that split. If the images were reshuffled, some that the model had trained on would land in the
validation set, and the validation metrics would look better than the model is (data leakage). A fixed
split per version also means a model card describes exactly which images a model was trained and
validated on. To add images, make a new version.

## The model card and the SHA-256

A `.tflite` file says nothing about how it was made. `model_card.json` records it, and the SHA-256 ties
the card to the file: the app writes the hash of the model it used in every `analysis.json`. From any
breathing curve in the dashboard, one can go back to the model, its training run and its images.

## Fixed versions

**Ultralytics 8.4.82**, built into our own image (`Dockerfile`):

- No Ultralytics image contains the tools of the TFLite export (onnx2tf, TensorFlow). Ultralytics
  installs them on the first export, at the versions of the day, and only if the container runs as
  root. Installed once in the image at fixed versions, the export gives the same result on every
  machine.
- From 8.4.83 on, Ultralytics replaces the TFLite export by Google's LiteRT. 8.4.82 is the last version
  with the export the app was checked with.

**`end2end=True` at the export** gives the `[1, 300, 7]` output the app reads (boxes already sorted,
no NMS step on the phone). It is written in the code rather than left to an Ultralytics default, which
has changed between versions.

**Label Studio 1.23**, pinned by digest in `docker-compose.yml`: its database is copied between
machines, and a newer Label Studio converts it to a format an older one cannot open.

To upgrade either one: change the version, train and export again, check the model with
`check_model.py` and in the app, then commit, and rebuild on every machine
(`docker compose up -d --build`).

## Synthetic data for the tutorial and the tests

The repository is public and patient images cannot leave the hospital. A synthetic dataset lets anyone
run the whole chain, and lets the tests check it, without them. It only checks that the chain works,
not that a model is good: that is measured on real validation images.

## Files belong to the data folder, not the repository

The repository holds code only; `../3DRespiView-Results/` holds every image, annotation and model, and
is copied between machines with the Viewer's `scripts/sync_results.py`. The `.gitignore` lists the data
folders so that a stray copy can never be committed.
