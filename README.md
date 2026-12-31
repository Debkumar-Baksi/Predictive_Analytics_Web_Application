# Predictive Analytics Web Application

An end-to-end machine learning web application designed to estimate outcome probabilities from structured input features.

## Tech Stack

- FastAPI
- TensorFlow / Keras
- Python
- HTML / CSS / JavaScript

## Features

- Synthetic dataset generation with scoring and thresholding logic.
- Dense neural network trained using TensorFlow/Keras on structured tabular data.
- RESTful inference API built with FastAPI and CORS support.
- Web frontend to input features and display real-time predictions.
- Standalone script for testing model inference from the command line.

## Demo

- [LinkedIn Demo](https://www.linkedin.com/posts/debkumar-baksi-269738279_machinelearning-deeplearning-tensorflow-activity-7407775052437377024-x62U?utm_source=share&utm_medium=member_desktop&rcm=ACoAAEPrDnEBVjAz3BltRhVC2Ye2Hln8TZTZw70)

## Project Layout

```text
Predictive_Analytics_Web_Application/
├── backend/
│   ├── crush_model.keras     # Trained Keras model file
│   └── main.py              # FastAPI application serving predictions
├── frontend/
│   └── index.html           # HTML/JavaScript user interface
├── synthetic_data/
│   ├── crush_dataset.csv    # Generated synthetic dataset
│   ├── manipulate_data.py   # Script to check class distributions
│   └── synthetic_data.py    # Script generating the synthetic dataset
├── logs.md                  # Project logs
├── testing.py               # Local model inference test script
└── tf_model.py              # Model architecture definition and training script
```

## Prerequisites

The Python scripts require Python 3 and the following libraries:
- `fastapi`
- `uvicorn`
- `tensorflow`
- `pandas`
- `numpy`
- `pydantic`

## How to Run

### 1. Start the Backend API

Navigate to the `backend` directory and launch the Uvicorn server:

```bash
cd backend
uvicorn main:app --reload
```

The API will run at `http://127.0.0.1:8000`.

### 2. Run the Frontend

Open `frontend/index.html` directly in any standard web browser.

### Optional: Retrain or Test

- To regenerate the dataset:
  ```bash
  cd synthetic_data
  python synthetic_data.py
  ```
- To retrain and save the neural network model:
  ```bash
  python tf_model.py
  ```
- To test model predictions directly:
  ```bash
  python testing.py
  ```

## Documentation

For an in-depth breakdown of the codebase architecture, modules, and API inputs/outputs, see [docs/GUIDE.md](docs/GUIDE.md).
