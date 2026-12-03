
from pathlib import Path
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

DATA = Path("data/processed")
MODELS = Path("models")

VARIABLES = ["P-PDG", "P-TPT"]
OBJETIVO = "clase_objetivo"


def entrenar_modelos():

    print("Cargando datos...")

    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "validation.parquet")

    X_train = train[VARIABLES]
    y_train = train[OBJETIVO]

    X_val = val[VARIABLES]
    y_val = val[OBJETIVO]

    modelos = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            n_jobs=-1,
            random_state=42
        )
    }

    resultados = []

    MODELS.mkdir(parents=True, exist_ok=True)

    for nombre, clasificador in modelos.items():

        print(f"\nEntrenando {nombre}...")

        pasos = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if nombre == "Logistic Regression":
            pasos.append(("scaler", StandardScaler()))

        pasos.append(("classifier", clasificador))

        modelo = Pipeline(pasos)

        modelo.fit(X_train, y_train)

        predicciones = modelo.predict(X_val)

        accuracy = accuracy_score(y_val, predicciones)
        f1_macro = f1_score(
            y_val, predicciones, average="macro"
        )
        f1_weighted = f1_score(
            y_val, predicciones, average="weighted"
        )

        resultados.append({
            "Modelo": nombre,
            "Accuracy": accuracy,
            "F1 Macro": f1_macro,
            "F1 Weighted": f1_weighted
        })

        print("Accuracy:", round(accuracy, 4))
        print("F1 Macro:", round(f1_macro, 4))

        print("\nReporte de clasificacion:")
        print(classification_report(
            y_val,
            predicciones,
            zero_division=0
        ))

        nombre_archivo = nombre.lower().replace(" ", "_")

        joblib.dump(
            modelo,
            MODELS / f"{nombre_archivo}.pkl"
        )

    # Guardar comparacion
    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        "reports/comparacion_modelos.csv",
        index=False
    )

    print("\n========== COMPARACION FINAL ==========")
    print(tabla.to_string(index=False))

    print("\nResultados guardados en reports/comparacion_modelos.csv")


if __name__ == "__main__":
    entrenar_modelos()
