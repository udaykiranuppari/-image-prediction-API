# Pneumonia Detection API

## Project Overview

This project is a simple Image Prediction API built using **TensorFlow** and **FastAPI**. It predicts whether a chest X-ray image is **NORMAL** or **PNEUMONIA**.

## Technologies Used

* Python
* TensorFlow / Keras
* FastAPI
* NumPy
* Pillow
* Uvicorn

## Dataset

Dataset Used:
**Chest X-Ray Images (Pneumonia)** from Kaggle

Folder Structure:

```
Pneumonia_Detection_API/
 chest_xray/
 train/
 val/
 test/

 train.py
 app.py
 requirements.txt
 README.md
 model.keras
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python train.py
```

After training, a file named `model.keras` will be created.

## Run the API

Start the FastAPI server:

```bash
uvicorn app:app --reload
```

Open your browser:

```
http://127.0.0.1:8000/docs
```

## API Endpoint

### POST `/predict`

Upload a chest X-ray image (`.jpg`, `.jpeg`, or `.png`).

### Sample Response

```json
{
  "prediction": "PNEUMONIA",
  "confidence": "97.45%"
}
```

or

```json
{
  "prediction": "NORMAL",
  "confidence": "95.80%"
}
```

## Project Workflow

1. Download the chest X-ray dataset.
2. Train the CNN model using `train.py`.
3. Save the trained model as `model.keras`.
4. Start the FastAPI server using `app.py`.
5. Upload a chest X-ray image.
6. Receive the prediction and confidence score in JSON format.

## Author

Name: Uday


