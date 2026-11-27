# Laboratorio MLOps - API con FastAPI y Docker

Proyecto desarrollado como parte del laboratorio de MLOps para implementar una API de predicción basada en un modelo de Machine Learning y desplegarla mediante Docker en un entorno cloud.

## Objetivo

Construir una solución que permita:

- Entrenar un modelo de Machine Learning.
- Serializar el modelo en un archivo `model.pkl`.
- Crear una API con FastAPI.
- Validar datos de entrada utilizando Pydantic.
- Ejecutar predicciones mediante el endpoint `POST /predict`.
- Empaquetar la solución utilizando Docker.
- Ejecutar pruebas automatizadas.
- Desplegar la API en la nube.

## Modelo de Machine Learning

Se utilizó el dataset Iris disponible en Scikit-learn.

El modelo implementado es:

- Random Forest Classifier
- 100 estimadores
- `random_state=42`

El modelo fue entrenado y posteriormente serializado utilizando `joblib`.

Archivo generado:

```text
model.pkl
```

Durante el entrenamiento se obtuvo una precisión aproximada de:

```text
Accuracy: 0.90
```

## Estructura del proyecto

```text
mlops_api_docker/
├── .github/
│   └── workflows/
│       └── tests.yml
├── tests/
│   └── test_api.py
├── .dockerignore
├── .gitignore
├── Dockerfile
├── entrenar_modelo.py
├── main.py
├── model.pkl
├── README.md
└── requirements.txt
```

## API

La aplicación fue desarrollada utilizando FastAPI.

Endpoints disponibles:

### GET /

Verifica que la API se encuentra disponible.

### GET /health

Valida que la API y el modelo estén correctamente cargados.

Respuesta esperada:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### POST /predict

Recibe las características de una flor Iris y devuelve la clasificación realizada por el modelo.

Ejemplo de entrada:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Ejemplo de respuesta:

```json
{
  "prediction": 0,
  "class_name": "setosa"
}
```

## Validación de datos

Los datos de entrada son validados mediante Pydantic.

Todos los valores deben ser numéricos y mayores que cero.

Si se envía un valor inválido o falta un campo requerido, la API responde con código HTTP:

```text
422 Validation Error
```

## Instalación local

Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Ejecutar la API:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Swagger estará disponible en:

```text
http://localhost:8000/docs
```

## Pruebas automatizadas

Ejecutar las pruebas con:

```bash
python -m pytest -v
```

Se implementaron pruebas para:

- Verificación del endpoint `/health`.
- Predicción válida.
- Validación de valores negativos.
- Validación de campos faltantes.

Resultado esperado:

```text
4 passed
```

## Docker

Construir la imagen:

```bash
docker build -t ml-api-app .
```

Ejecutar el contenedor:

```bash
docker run -p 8000:8000 ml-api-app
```

Posteriormente Swagger estará disponible en:

```text
http://localhost:8000/docs
```

## Integración continua

Se configuró GitHub Actions para ejecutar automáticamente en cada actualización de la rama principal:

- Instalación de dependencias.
- Pruebas con Pytest.
- Construcción de la imagen Docker.

Esto permite validar automáticamente que la aplicación continúa funcionando correctamente.

## Despliegue en la nube

El proyecto fue desarrollado utilizando GitHub Codespaces y posteriormente desplegado mediante Render utilizando el Dockerfile del proyecto.

API pública:

```text
https://mlops-api-docker.onrender.com
```

Swagger:

```text
https://mlops-api-docker.onrender.com/docs
```

El despliegue utiliza una instancia gratuita de Render.

## Tecnologías utilizadas

- Python
- FastAPI
- Pydantic
- Scikit-learn
- Joblib
- Pytest
- Docker
- GitHub Codespaces
- GitHub Actions
- Render