from fastapi.testclient import TestClient

from main import app


client = TestClient(app)


def test_health():
    """Verifica que el endpoint de salud responda correctamente."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_correcto():
    """Verifica una predicción válida."""
    datos = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }

    response = client.post(
        "/predict",
        json=datos,
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == 0
    assert response.json()["class_name"] == "setosa"


def test_predict_valor_invalido():
    """Verifica que Pydantic rechace valores negativos."""
    datos = {
        "sepal_length": -5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }

    response = client.post(
        "/predict",
        json=datos,
    )

    assert response.status_code == 422


def test_predict_campo_faltante():
    """Verifica que Pydantic rechace solicitudes incompletas."""
    datos = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
    }

    response = client.post(
        "/predict",
        json=datos,
    )

    assert response.status_code == 422