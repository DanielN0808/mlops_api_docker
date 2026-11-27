from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def entrenar_modelo():
    """Entrena un modelo Random Forest con el dataset Iris y lo guarda."""

    iris = load_iris()

    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    modelo = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)

    precision = accuracy_score(
        y_test,
        predicciones,
    )

    ruta_modelo = Path(__file__).parent / "model.pkl"

    joblib.dump(
        modelo,
        ruta_modelo,
    )

    print(
        f"Modelo entrenado correctamente. Accuracy: {precision:.2f}"
    )

    print(
        f"Modelo guardado en: {ruta_modelo}"
    )


if __name__ == "__main__":
    entrenar_modelo()