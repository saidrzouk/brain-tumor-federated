# Brain Tumor Federated Learning

A research prototype for classifying brain MRI images into four classes:

- Glioma
- Meningioma
- Pituitary tumor
- No tumor

The project compares centralized training with federated learning under IID
and non-IID data distributions.

> This project is for research and educational use only. It is not a medical
> diagnostic tool.

## Project structure

```text
data/          Dataset download and IID/non-IID splitting
model/         VGG16 model, centralized training, and evaluation
federated/     Flower client, server, and configuration
app/           Gradio web app and CLI prediction
experiments/   IID, non-IID, centralized runs, and comparisons
tests/         Unit and integration tests
docker/        Dockerfiles for the server, clients, and app
report/        Final report and presentation
```

## Requirements

The project is run through Docker Compose. Install Docker Desktop, or Docker
Engine with Docker Compose, before starting the project. Python dependencies
are installed inside the Docker images.

## Dataset

For Docker Compose, place MRI images in `data/raw/` using one folder per
class:

```text
data/raw/
├── glioma/
├── meningioma/
├── pituitary/
└── no_tumor/
```

Raw data, trained model weights, experiment outputs, and report PDFs are
excluded from Git using `.gitignore`.

## Run the project with Docker Compose

The Compose setup starts a Flower server, three hospital clients, and the
Gradio web app on the shared network `fl_network`. Requirements: Docker
Desktop (or Docker Engine with Compose) and the dataset in `data/raw/`.

Build and start the complete system:

```bash
docker compose up --build
```

This starts the Flower server, three hospital clients, and the Gradio web app.
The clients train on separate data partitions, while the web app loads the
trained checkpoints from `model/saved_models/`.

Open <http://localhost:7860> to use the application.

The MRI images are mounted read-only into the hospital containers, not copied
into the images. The hospitals wait for the server to become ready and then
train on separate data partitions.

Useful commands:

```bash
docker compose logs -f server      # follow the federated rounds
docker compose logs -f hospital_1  # follow one hospital
docker compose ps                  # state of each container
docker compose down                # stop and remove the containers
```

To run only the federated training services:

```bash
docker compose up --build server hospital_1 hospital_2 hospital_3
```

## Project workflow

1. Place the MRI dataset in `data/raw/`.
2. Place the trained model checkpoints in `model/saved_models/`.
3. Build and start the containers with `docker compose up --build`.
4. Monitor the federated training through the server and hospital logs.
5. Open the Gradio app at <http://localhost:7860> and upload an MRI image.
6. Stop the system with `docker compose down`.

Useful Docker commands:

```bash
docker compose ps
docker compose logs -f server
docker compose logs -f hospital_1
docker compose down
```

## Testing and validation

Run the test suite from the project root:

```bash
pytest
```

