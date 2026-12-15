
import tensorflow as tf
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from io import BytesIO

# Load trained model
model = tf.keras.models.load_model("IDC_final_model.keras")

# Create FastAPI app
app = FastAPI(title="Breast Histopathology IDC API")

# Prediction threshold
threshold = 0.5


@app.get("/")
def home():
    return {"message": "IDC Classification API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # Read uploaded image
    image_bytes = await file.read()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    # Preprocessing
    image = image.resize((96, 96))
    img_array = np.asarray(image, dtype="float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    probability = float(model.predict(img_array, verbose=0)[0][0])

    predicted_label = (
        "IDC" if probability >= threshold else "Non-IDC"
    )

    return {
        "prediction": predicted_label,
        "probability": probability,
        "threshold": threshold
    }
