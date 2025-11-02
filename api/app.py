"""
    Простой API на FastAPI для предсказания оттока клиентов
"""


from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any
import joblib
import numpy as np

# Загружаем сохранённый sklearn Pipeline - препроцессинг + модель
MODEL_PATH = "artifacts/model_pipeline.joblib"
model = joblib.load(MODEL_PATH)

app = FastAPI(title="Churn sklearn API (simple)", version="1.0.0")

class ClientPayload(BaseModel):
    """
        Принимаем любые поля в CSV, кроме Целевой
    """
    
    __root__: Dict[str, Any]

@app.post("/predict")
def predict(payload: ClientPayload):
    """
        Передаем словарь в пайплайн
    """

    X = [payload.__root__]

    # Вероятность класса равно одному
    proba = float(model.predict_proba(X)[:, 1][0])
    pred = int(proba >= 0.5)

    return {"churn_proba": proba, "churn_pred": pred}