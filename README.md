# 3DRespiView Trainer

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.82%20YOLO26n--OBB-111F68)
![Label Studio](https://img.shields.io/badge/Label%20Studio-1.23-FF7557)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

3DRespiView measures the breathing of infants with a depth camera plugged into a phone. To know which
pixels belong to the chest and belly, the Android app runs a small YOLO model on each infrared (IR)
frame: it returns an **oriented box** around the thoraco-abdominal region. This repository makes that
model: annotate IR frames, train, and export a `.tflite` file for the app.

```mermaid
flowchart LR
    A["IR frames<br/>1_raw_data/"] -->|annotate| B["Label Studio<br/>2_label_studio/"]
    B -->|export YOLO| C["dataset version<br/>3_yolo_dataset/v4_obb/"]
    C -->|pipeline.py| D["training run<br/>4_training_results/v4_obb/"]
    D -->|--tflite| E["model_torse_v4_obb.tflite<br/>+ model_card.json"]
    E -->|copy into the app| F["Android app"]
```

Everything runs in Docker: nothing to install but Docker and git. No patient data is ever stored in
this repository (it is public): the data lives next to it, in `../3DRespiView-Results/training/`.

## Install

1. Install [Docker](https://docs.docker.com/get-docker/) and git.
2. Clone this repository and create the data folders next to it:
   ```bash
   mkdir -p ~/Documents/POLYMTL && cd ~/Documents/POLYMTL
   git clone https://github.com/NolanBeaujault/3DRespiView-Trainer.git
   mkdir -p 3DRespiView-Results/training/{1_raw_data,2_label_studio}
   ```
3. On Linux only, tell Docker which machine it is: `cp .env.example .env`, then uncomment the lines
   for your case (with or without NVIDIA GPU, and your user ids from `id -u` and `id -g`). A Mac
   (Apple Silicon) needs no `.env`.
4. Build and start (the first build takes a few minutes):
   ```bash
   cd 3DRespiView-Trainer
   docker compose up -d --build
   ```

| Service | Where |
|---|---|
| Label Studio (annotation) | http://localhost:8080 |
| Training container | `docker exec -it yolo-training …` |

## Documentation

| | |
|---|---|
| **Start here** | [Tutorial: train a model on synthetic data](docs/tutorials/01_train_on_synthetic_data.md) (10 minutes, no patient image) |
| How-to | [Train a new model for the app](docs/how-to/train_a_model_for_the_app.md), from IR frames to the phone |
| Reference | [Files and formats](docs/reference/files_and_formats.md): folders, labels, `split.json`, `model_card.json`, model output |
| Explanation | [Design choices](docs/explanation/design_choices.md): why oriented boxes, why the split is never redone, why fixed versions |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md): rules, code and documentation style |

Every script documents its options: `docker exec yolo-training python scripts/pipeline.py --help`.

## Tests

```bash
python3 -m unittest discover -s tests     # Ultralytics replaced by a stand-in: no GPU, no download
```

## Related repositories

- [3DRespiView Viewer](https://github.com/sadc-lab/3DRespiView_Mobile-server): dashboard that imports the
  phone's sessions and computes the breathing curves; also holds the scripts that copy and synchronise
  `3DRespiView-Results` between machines.
- The Android app, which records the sessions and runs the model exported here.
