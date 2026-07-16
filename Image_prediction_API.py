from fastapi import FastAPI, File, UploadFile
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import numpy as np

app = FastAPI()

model = load_model("model.keras")

@app.get("/")
def home():
    return {"message": "Pneumonia Detection API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    img = Image.open(file.file).convert("RGB")

    img = img.resize((224, 224))

    img = image.img_to_array(img)

    img = img / 255.0

    img = np.expand_dims(img, axis=0)


    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        result = "PNEUMONIA"
        confidence = prediction[0][0]
    else:
        result = "NORMAL"
        confidence = 1 - prediction[0][0]

    return {
        "prediction": result,
        "confidence": round(float(confidence), 2)
    }