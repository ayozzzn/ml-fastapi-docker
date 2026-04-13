from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np

app = FastAPI()
model = joblib.load("model.joblib")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

class PredictRequest(BaseModel):
    features: List[float]

@app.get("/")
def root():
    return {"message": "ML API is running"}

@app.post("/predict")
def predict(request: PredictRequest):
    if len(request.features) != 4:
        raise HTTPException(status_code=422, detail="Need exactly 4 numbers")
    X = np.array(request.features).reshape(1, -1)
    prediction = int(model.predict(X)[0])
    return {
        "prediction": prediction,
        "class_name": CLASS_NAMES[prediction],
        "probabilities": model.predict_proba(X)[0].tolist()
    }
