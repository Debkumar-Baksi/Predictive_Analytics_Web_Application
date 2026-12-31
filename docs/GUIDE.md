# Codebase Guide

This guide explains the architecture, modules, configuration, and data formats of the Predictive Analytics Web Application.

## System Architecture

The application consists of four primary components:
1. **Data Generation Pipeline**: Creates synthetic structured tabular data with known behavioral rules.
2. **Model Training Pipeline**: Compiles and trains a feedforward neural network using TensorFlow/Keras.
3. **API Backend**: Exposes a prediction endpoint via FastAPI.
4. **Web Frontend**: A single-page client interface interacting with the backend API via HTTP `fetch` requests.

---

## Modules and Scripts

### 1. Synthetic Data Generation (`synthetic_data/`)

#### `synthetic_data/synthetic_data.py`
Generates `crush_dataset.csv` with 500 samples using a fixed random seed (`42`).

- **Features generated**:
  - `looks`: Integer between 1 and 10.
  - `height`: Integer between 150 and 194 cm.
  - `confidence`: Integer between 1 and 10.
  - `talk_frequency`: Integer between 1 and 10.
  - `shared_interests`: Integer between 1 and 10.
- **Label assignment**:
  Calculates a linear score:
  $$\text{score} = 0.3(\text{looks}) + 0.1\left(\frac{\text{height} - 150}{45}\right) + 0.25(\text{confidence}) + 0.2(\text{talk\_frequency}) + 0.25(\text{shared\_interests})$$
  The target label `likes_you` is set to `1` if `score > 5.5`, and `0` otherwise.
- **Output**: Saves rows to `crush_dataset.csv`.

#### `synthetic_data/manipulate_data.py`
Loads `crush_dataset.csv` and prints the frequency distribution of the target column `likes_you`.

---

### 2. Model Definition and Training (`tf_model.py`)

Loads the dataset from `synthetic_data/crush_dataset.csv` and trains a binary classifier:

- **Input Features ($X$)**: `looks`, `height`, `confidence`, `talk_frequency`, `shared_interests`.
- **Target ($y$)**: `likes_you`.
- **Neural Network Architecture**:
  - Layer 1: Dense, 8 units, ReLU activation, input dimension = 5.
  - Layer 2: Dense, 4 units, Sigmoid activation.
  - Layer 3 (Output): Dense, 1 unit, Sigmoid activation.
- **Compilation Settings**:
  - Optimizer: `adam`
  - Loss Function: `binary_crossentropy`
  - Metrics: `accuracy`
- **Training Settings**:
  - Epochs: `100`
  - Batch size: `16`
- **Artifact**: Saves the trained model to `crush_model.keras`.

---

### 3. Inference Testing (`testing.py`)

Demonstrates local inference without running the web service:
- Loads `crush_model.keras`.
- Passes a fixed test sample: `[[8, 175, 7, 6, 9]]`.
- Evaluates output probability against a `0.5` threshold and prints the prediction.

---

### 4. Backend Service (`backend/main.py`)

A FastAPI service that serves predictions from `crush_model.keras`.

- **CORS Configuration**: Configured with wildcard permissions (`allow_origins=["*"]`, `allow_methods=["*"]`, `allow_headers=["*"]`) to allow local frontend access.
- **Data Schema (`CrushInput`)**:
  - `looks`: `int`
  - `height`: `int`
  - `confidence`: `int`
  - `talk_frequency`: `int`
  - `shared_interests`: `int`
- **Route**: `POST /predict`
  - Accepts a JSON body matching `CrushInput`.
  - Formats data into a 2D NumPy array: `[[looks, height, confidence, talk_frequency, shared_interests]]`.
  - Runs `model.predict(x)`.
  - Returns probability and boolean decision based on threshold $\ge 0.5$.

---

### 5. Frontend Client (`frontend/index.html`)

Single-page application containing input fields for the 5 attributes.
- **Interaction**: The `predict()` function reads numerical values from the inputs and sends an HTTP POST request to `http://127.0.0.1:8000/predict`.
- **Display**: Parses the returned JSON and updates the `#result` heading element with the probability formatted to two decimal places and the decision text.

---

## Input and Output Reference

### Endpoint: `POST /predict`

#### Request Headers
```text
Content-Type: application/json
```

#### Request Body (JSON)
```json
{
  "looks": 8,
  "height": 175,
  "confidence": 7,
  "talk_frequency": 6,
  "shared_interests": 9
}
```

#### Response Body (JSON)
```json
{
  "probability": 0.7423155307769775,
  "likes_you": true
}
```

- `probability` (`float`): Raw sigmoid activation output from the final neural network layer (range: 0 to 1).
- `likes_you` (`bool`): `true` if `probability >= 0.5`, otherwise `false`.
