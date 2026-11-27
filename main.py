from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field


app = FastAPI(
    title="API de Clasificación Iris",
    description="API para realizar predicciones con un modelo Random Forest.",
    version="1.0.0",
)

ruta_modelo = Path(__file__).parent / "model.pkl"

modelo = joblib.load(ruta_modelo)

clases = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}


class IrisInput(BaseModel):
    """Datos de entrada requeridos para realizar una predicción."""

    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


@app.get("/")
def inicio():
    """Confirma que la API está disponible."""
    return {
        "mensaje": "API de clasificación Iris funcionando"
    }


@app.get("/health")
def health():
    """Confirma que la API y el modelo están disponibles."""
    return {
        "status": "ok",
        "model_loaded": modelo is not None,
    }


@app.post("/predict")
def predict(datos: IrisInput):
    """Realiza una predicción utilizando el modelo entrenado."""

    entrada = [[
        datos.sepal_length,
        datos.sepal_width,
        datos.petal_length,
        datos.petal_width,
    ]]

    prediccion = int(
        modelo.predict(entrada)[0]
    )

    return {
        "prediction": prediccion,
        "class_name": clases[prediccion],
    }