
from pathlib import Path
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

DATA = Path("data/processed")
MODELS = Path("models")
REPORTS = Path("reports")

VARIABLES = ["P-PDG", "P-TPT"]
OBJETIVO = "clase_objetivo"

CLASES = [0, 1, 3, 5, 6]


def evaluar_modelo_final():

    print("Cargando conjuntos de datos...")

    train = pd.read_parquet(DATA / "train.parquet")
    val = pd.read_parquet(DATA / "validation.parquet")
    test = pd.read_parquet(DATA / "test.parquet")

    # Combinar entrenamiento y validacion
    desarrollo = pd.concat(
        [train, val],
        ignore_index=True
    )

    # Verificar que no haya archivos compartidos
    grupos_desarrollo = set(desarrollo["grupo_origen"])
    grupos_test = set(test["grupo_origen"])

    assert grupos_desarrollo.isdisjoint(grupos_test)

    X_train = desarrollo[VARIABLES]
    y_train = desarrollo[OBJETIVO]

    X_test = test[VARIABLES]
    y_test = test[OBJETIVO]

    print("Registros de entrenamiento:", len(X_train))
    print("Registros de prueba:", len(X_test))

    # Modelo seleccionado: Decision Tree inicial
    modelo = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier(
            max_depth=12,
            random_state=42
        ))
    ])

    print("\nEntrenando modelo final...")

    modelo.fit(X_train, y_train)

    # Evaluacion final
    print("\nEvaluando con datos de prueba...")

    predicciones = modelo.predict(X_test)

    accuracy = accuracy_score(y_test, predicciones)

    f1_macro = f1_score(
        y_test,
        predicciones,
        average="macro"
    )

    print("\n========== RESULTADOS FINALES ==========")
    print("Accuracy:", round(accuracy, 4))
    print("F1 Macro:", round(f1_macro, 4))

    print("\nReporte de clasificacion:")

    reporte = classification_report(
        y_test,
        predicciones,
        labels=CLASES,
        output_dict=True,
        zero_division=0
    )

    print(classification_report(
        y_test,
        predicciones,
        labels=CLASES,
        zero_division=0
    ))

    print("\nMatriz de confusion:")

    matriz = confusion_matrix(
        y_test,
        predicciones,
        labels=CLASES
    )

    print(matriz)

    # Guardar modelo final
    MODELS.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        modelo,
        MODELS / "final_model.pkl"
    )

    # Guardar resultados
    REPORTS.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        matriz,
        index=CLASES,
        columns=CLASES
    ).to_csv(REPORTS / "matriz_confusion_final.csv")

    pd.DataFrame(reporte).transpose().to_csv(
        REPORTS / "evaluacion_final.csv"
    )

    print("\nModelo final guardado:")
    print("models/final_model.pkl")

    print("\nEvaluacion guardada en reports/")

    print("\n========== PROCESO COMPLETADO ==========")


if __name__ == "__main__":
    evaluar_modelo_final()
