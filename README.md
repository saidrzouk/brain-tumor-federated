<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark-mode.png">
  <img src="assets/logo-light-mode.png" alt="NeuroFed" width="360">
</picture>

# NeuroFed: Federated Brain Tumor MRI Classification

**Hospitals train one model together without sharing their images.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Flower](https://img.shields.io/badge/Flower-1.x-F2B705)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

<img src="assets/app-screenshot.png" alt="NeuroFed web app classifying a brain MRI scan" width="850">

| Centralized | Federated, IID | Federated, non-IID |
| :---: | :---: | :---: |
| **95.2%** | **94.2%** | **93.5%** |

Test accuracy on the same 1,440 held-out images.

</div>

A research prototype that classifies brain MRI scans into four classes
(**glioma**, **meningioma**, **pituitary tumor**, **no tumor**) and studies how
**federated learning** compares with **centralized training**, under both IID
and non-IID data distributions. Several simulated "hospitals" train a shared
VGG16 model without ever exchanging their images, and a Gradio web app lets you
try the resulting models on your own scans.

> **Disclaimer:** this project is for research and educational purposes only.
> It is not a medical device and must not be used for diagnosis or any clinical
> decision.

---

## Table of contents

- [Features](#features)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Quick start (Docker)](#quick-start-docker)
- [Running without Docker](#running-without-docker)
- [Experiments](#experiments)
- [Web app](#web-app)
- [Configuration](#configuration)
- [Memory requirements](#memory-requirements)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Acknowledgements](#acknowledgements)

---

## Features

- **Three training setups on the same model and test set:** centralized,
  federated IID, and federated non-IID.
- **Federated learning with [Flower](https://flower.ai):** FedAvg strategy,
  configurable number of rounds, and fault tolerance (training continues when
  fewer than all hospitals are available).
- **Realistic data partitioning:** class-balanced IID split and a
  Dirichlet-based non-IID split (`alpha = 0.5`) that gives each hospital a
  different class mix.
- **Transfer learning:** ImageNet-pretrained VGG16 with frozen convolutional
  layers and a small trainable classification head.
- **Containerized deployment:** one `docker compose up` starts the server,
  three hospital clients and the web app on a shared network.
- **Interactive web app:** upload an MRI image, pick a model, and see the class
  probabilities.
- **Automated tests** for the dataset pipeline, model, client, server and a full
  federated round.

## How it works

```mermaid
flowchart LR
    S["Flower server<br/>FedAvg, 10 rounds"]
    H1["hospital_1<br/>local MRI partition"]
    H2["hospital_2<br/>local MRI partition"]
    H3["hospital_3<br/>local MRI partition"]
    S <-->|"global / updated weights"| H1
    S <-->|"global / updated weights"| H2
    S <-->|"global / updated weights"| H3
    M[("model/saved_models")] --> W["Gradio web app<br/>:7860"]
```

Each round:

1. The server sends the current global model to the hospitals.
2. Each hospital trains it locally for a few epochs on its own images.
3. Hospitals return only the updated weights, never any images.
4. The server averages the weights with FedAvg, weighted by the number of
   local training images.
5. Hospitals evaluate the new global model on the shared test set.

**Model.** VGG16 (ImageNet weights) with frozen convolutional layers and a head
of `Linear(25088, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 4)`. Inputs are
resized to 224x224 and normalized with ImageNet statistics.

**Data split.** All images are pooled, then 20% are held out as a stratified
test set shared by every experiment (seed 42). The remaining images form the
training pool, which is divided among 3 clients (IID or non-IID) or used whole
for centralized training, with a 15% validation split.

## Project structure

```text
data/          Dataset download, splitting and IID / non-IID partitioning
model/         VGG16 model, centralized training and evaluation
federated/     Flower client, server and configuration
experiments/   Centralized, IID and non-IID runs, plots and comparison
app/           Gradio web app and prediction logic
tests/         Unit and integration tests
docker/        Dockerfiles for the server, clients and web app
report/        Final report and presentation
assets/        Logo, screenshot and social preview image
```

---

## Quick start (Docker)

**Requirements:** Docker Desktop (or Docker Engine with Compose) and enough
memory, see [Memory requirements](#memory-requirements).

1. **Clone the repository:**

   ```bash
   git clone https://github.com/saidrzouk/brain-tumor-federated.git
   cd brain-tumor-federated
   ```

2. **Get the dataset** (once, on your computer). This uses the public
   [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
   from Kaggle and arranges it under `data/raw/`:

   ```bash
   pip install kagglehub
   python data/download_dataset.py
   ```

   If the automatic download fails, download and extract the dataset manually,
   then run `python data/download_dataset.py --source <extracted_folder>`.
   Expected layout:

   ```text
   data/raw/
   ├── glioma/
   ├── meningioma/
   ├── no_tumor/
   └── pituitary/
   ```

3. **Start everything:**

   ```bash
   docker compose up --build
   ```

   This launches the Flower server (port `8080`), three hospital clients
   (`hospital_1` to `hospital_3`) and the web app (port `7860`) on the shared
   `fl_network`. The images are mounted read-only into the hospital containers,
   not copied into the images, and hospitals wait for the server to be healthy
   before connecting.

4. **Open the app** at <http://localhost:7860>. It needs trained checkpoints in
   `model/saved_models/`, see [Web app](#web-app).

Useful commands:

```bash
docker compose logs -f server       # follow the federated rounds
docker compose logs -f hospital_1   # follow one hospital
docker compose ps                   # state of each container
docker compose down                 # stop and remove the containers
```

To run only the federated training, without the web app:

```bash
docker compose up --build server hospital_1 hospital_2 hospital_3
```

## Running without Docker

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/download_dataset.py
```

Start the server and the clients in separate terminals, from the project root:

```bash
python -m federated.server
CLIENT_ID=1 python -m federated.client
CLIENT_ID=2 python -m federated.client
CLIENT_ID=3 python -m federated.client
```

On Windows PowerShell, set the variable with `$env:CLIENT_ID = "1"` before each
client command. By default clients connect to `127.0.0.1:8080`.

## Experiments

All experiment scripts run from the project root and write CSV metrics to
`experiments/results/` and plots to `experiments/results/plots/`.

| Command | What it does |
| --- | --- |
| `python experiments/run_centralized.py` | Trains the centralized baseline (10 epochs by default; `--epochs`, `--batch-size`, `--lr` available) and saves the best checkpoint by validation accuracy. |
| `python experiments/run_iid.py` | Federated training with an IID partition, simulated sequentially in one process. |
| `python experiments/run_noniid.py` | Same as above with a non-IID (Dirichlet) partition. |
| `python experiments/compare_results.py` | Prints the final test accuracy and loss of the centralized, IID and non-IID setups (`--output` saves it as CSV). Run `python -m model.evaluate` first for the centralized row. |

The sequential simulations train the clients one after another, so they need far
less memory than the containerized setup and are the recommended way to run the
full experiments on a laptop.

To evaluate the centralized model on the test set (accuracy, loss, macro
precision / recall / F1, per-class scores and confusion matrix):

```bash
python -m model.evaluate 
```

### Results

| Setup | Test accuracy | Test loss |
| --- | --- | --- |
| Centralized | 95.21% | 0.1298 |
| Federated, IID | 94.17% | 0.3529 |
| Federated, non-IID | 93.54% | 0.4116 |

## Web app

The Gradio app (`app/app.py`) lets you upload an MRI image, choose a model and
see the predicted class with its probabilities. Run it with Docker (included in
`docker compose up`) or locally:

```bash
python app/app.py
```

It loads checkpoints from `model/saved_models/`:

| Dropdown entry | Expected file |
| --- | --- |
| Centralized VGG16 | `vgg16_centralized.pth` |
| Federated VGG16 (IID) | `vgg16_iid.pth` |
| Federated VGG16 (Non-IID) | `vgg16_noniid.pth` |


## Configuration

Federated settings live in `federated/flower_config.py`:

| Setting | Default | Description |
| --- | --- | --- |
| `NUM_ROUNDS` | `10` | Number of federated rounds |
| `NUM_CLIENTS` | `3` | Number of hospitals |
| `MIN_FIT_CLIENTS` / `MIN_EVALUATE_CLIENTS` / `MIN_AVAILABLE_CLIENTS` | `2` | Minimum hospitals the server needs to run a round |
| `LOCAL_EPOCHS` | `3` | Local epochs per round |
| `BATCH_SIZE` | `16` | Local batch size |
| `LEARNING_RATE` | `1e-4` | Adam learning rate |

Environment variables:

| Variable | Used by | Description |
| --- | --- | --- |
| `SERVER_ADDRESS` | server, clients | Server address. Default `127.0.0.1:8080`; Compose uses `0.0.0.0:8080` for the server and `server:8080` for clients. |
| `CLIENT_ID` | clients | Hospital number (1 to `NUM_CLIENTS`), selects the data partition. |
| `SPLIT_TYPE` | clients | `iid` (default) or `noniid`. Add it to the hospital services in `docker-compose.yml` to run the non-IID setup in Docker. |
| `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT` | web app | Host and port (default `0.0.0.0:7860`). |

**Changing the number of hospitals.** Add or remove `hospital_N` services in
`docker-compose.yml` and keep `NUM_CLIENTS` in `federated/flower_config.py` and
`N_CLIENTS` in `data/split_data.py` in sync. With the default minimum of 2
clients, training continues if one hospital stops
(`docker compose stop hospital_2`) and it can rejoin later.

## Memory requirements

Training VGG16 on CPU is memory hungry, and the three hospitals train at the
same time. Measured on a 16 GB Windows laptop with Docker Desktop (WSL2), each
client used about 2.3 GB at the start of training and 3.5 GB when the kernel
killed one, and the server used about 1.9 GB. The four containers need roughly
**12.5 GB or more** for Docker alone.

- Run the containerized training on a machine with 24 GB of RAM or more (or give
  Docker at least 14 GB), or on Colab.
- On Windows (WSL2), set the limit in `C:\Users\<you>\.wslconfig`
  (`[wsl2]`, `memory=14GB`, `swap=8GB`), then run `wsl --shutdown` and restart
  Docker Desktop. Check it with `docker run --rm alpine free -m`.
- On a smaller machine, use `python experiments/run_iid.py` and
  `python experiments/run_noniid.py`, which train the clients sequentially.

The Docker images are CPU-only. A CUDA build would need a different
`TORCH_INDEX_URL` build argument and the NVIDIA Container Toolkit (not tested).

## Testing

```bash
pytest
```

The suite covers the dataset and partitioning logic, the model, the Flower
client and server, and an end-to-end federated round. Some tests need the
dataset in `data/raw/`.

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| `FileNotFoundError ... data/raw/glioma` | The dataset is missing. Run `python data/download_dataset.py` on the host. |
| Container shows `Exited (137)` or keeps restarting; server log stops after `configure_fit` | The Docker VM ran out of memory. See [Memory requirements](#memory-requirements). `docker inspect <container> --format "{{.State.OOMKilled}}"` may print `false` even then; on WSL2 confirm with `wsl -d docker-desktop dmesg \| findstr /i "oom killed"`. |
| Hospitals keep restarting | Check `docker compose logs hospital_1`. They retry up to 3 times. |
| App says "weights ... were not found" | The checkpoint for that model is missing from `model/saved_models/`, see [Web app](#web-app). |

## Acknowledgements

- [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
  by Masoud Nickparvar (Kaggle)
- [Flower](https://flower.ai), [PyTorch](https://pytorch.org) and
  [Gradio](https://www.gradio.app)
